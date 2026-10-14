"""
vLLM GSM8K evaluation. Works for the base model alone or the base model + GRPO
LoRA adapter, controlled by USE_ADAPTER below.

Install first:   pip install vllm peft datasets

What changed vs. the HF-transformers version:
  1. vLLM engine (continuous batching + PagedAttention) replaces model.generate
  2. LoRA adapter is merged once with peft, saved to disk, and loaded by vLLM
     (cached, so later runs skip the merge)
  3. No manual batching / sorting / per-GPU threads: vLLM schedules all
     sequences itself. All attempts use SamplingParams(n=MAX_ATTEMPTS).
  4. Questions are processed in chunks so you still get live per-question logs
     and running accuracy after each chunk.
  5. Scoring, answer parsing and the CSV output are unchanged.

Dropped: the BoxedAfterThinkStop early-stop (vLLM has no regex stop criteria).
Sequences now end on EOS or MAX_NEW_TOKENS. Answer extraction still takes the
LAST \\boxed{...}, so only a model that keeps talking and boxes something else
after its first answer could score differently from the HF version.
"""

import csv
import gc
import os
import re
import time

from datasets import load_dataset
from transformers import AutoTokenizer


# ============================================================
# 1. CONFIGURATION
# ============================================================

base_model_id = "AryanK123/Llama-3.2-1B-Instruct_SFT_Math-220kv00.04"
adapter_id = "AryanK123/Llama-3.2-1B-GRPO-DeepMath-01-MathbERT"

# False -> evaluate ONLY the base model (no adapter loaded)
# True  -> evaluate base model + GRPO LoRA adapter
USE_ADAPTER = True

MODEL_TAG = "grpo" if USE_ADAPTER else "base"
CSV_FILENAME = f"gsm8k_{MODEL_TAG}_evaluation_results.csv"
MERGED_DIR = f"_merged_{MODEL_TAG}_model"   # cache for the merged GRPO weights

MAX_NEW_TOKENS = 4096
MAX_ATTEMPTS = 2          # samples per question (pass@MAX_ATTEMPTS)
TEMPERATURE = 0.7
TOP_P = 0.9               # HF generate picks this up from Llama's generation_config;
                          # set to 1.0 if your repo's generation_config has no top_p
SEED = 42
SAMPLE_SIZE = 100

CHUNK_SIZE = 50           # questions per vLLM call (live logs after each chunk).
                          # Set >= SAMPLE_SIZE for max throughput (logs only at end).

# vLLM engine settings
DTYPE = "float16"         # T4/V100 need float16; use "bfloat16" on A100/L4/H100
TENSOR_PARALLEL = 1       # a 1B model fits on one GPU; raising this is rarely faster
GPU_MEM_UTIL = 0.85
MAX_MODEL_LEN = MAX_NEW_TOKENS + 1024     # prompt + generation budget

SYSTEM_PROMPT = (
    "You are a mathematical reasoning assistant. First, think through your steps "
    "carefully between <think> and </think> tags. Then, provide your final response "
    "and enclose the final answer inside \\boxed{}."
)

BOXED_RE = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")


# ============================================================
# 2. ANSWER PARSING  (unchanged)
# ============================================================

def parse_gsm8k_solution(full_answer):
    """GSM8K answers look like: <solution> #### <final numeric answer>."""
    if "#### " in full_answer:
        parts = full_answer.split("#### ")
        solution = parts[0].strip()
        answer = parts[-1].replace(",", "").strip()
        return solution, answer
    return full_answer.strip(), None


def extract_model_answer(text):
    """Extract the last \\boxed{...} answer (handles one level of nested braces)."""
    matches = BOXED_RE.findall(text)
    if matches:
        return matches[-1].strip().replace(",", "")
    return None


def to_number(s):
    """
    Turn a model answer into a float if it is really just a number, tolerating
    formatting: $, \\$, %, \\%, commas, \\text{units}, trailing words, 33.00,
    simple fractions like 3/4 or \\frac{3}{4}. Returns None if not numeric.
    """
    if s is None:
        return None

    s = str(s).strip()
    s = re.sub(r"\\(?:text|mbox|textbf|mathrm)\{([^{}]*)\}", r"\1", s)
    for junk in ["\\$", "$", "\\%", "%", "\\!", "\\,", "\\ ", "\\left", "\\right"]:
        s = s.replace(junk, "")
    s = s.replace("dfrac", "frac").replace(",", "").strip()

    # \frac{a}{b}
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", s.replace(" ", ""))
    if m:
        try:
            val = float(m.group(2)) / float(m.group(3))
            return -val if m.group(1) == "-" else val
        except ZeroDivisionError:
            return None

    # a/b
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", s)
    if m:
        try:
            return float(m.group(1)) / float(m.group(2))
        except ZeroDivisionError:
            return None

    # exactly one number, optionally surrounded by units/words ("18 dollars")
    nums = re.findall(r"-?\d+(?:\.\d+)?", s)
    if len(nums) == 1:
        return float(nums[0])

    return None


def answers_match(pred, gt):
    """True if the predicted answer equals the ground truth numerically."""
    if pred is None or gt is None:
        return False

    if pred == gt:
        return True

    pf, gf = to_number(pred), to_number(gt)
    if pf is not None and gf is not None:
        return abs(pf - gf) <= 1e-6 * max(1.0, abs(gf))

    return False


# ============================================================
# 3. MODEL PREP (merge LoRA once, on CPU, cache to disk)
# ============================================================

def prepare_model_path():
    """Return the model path/id vLLM should load."""
    if not USE_ADAPTER:
        return base_model_id

    if os.path.isdir(MERGED_DIR) and os.path.exists(os.path.join(MERGED_DIR, "config.json")):
        print(f"Using cached merged model in {MERGED_DIR}")
        return MERGED_DIR

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    print("Merging GRPO adapter into base weights (one-time, on CPU)...")
    model = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=torch.float32)
    model = PeftModel.from_pretrained(model, adapter_id)
    model = model.merge_and_unload()
    model = model.to(torch.float16 if DTYPE == "float16" else torch.bfloat16)
    model.save_pretrained(MERGED_DIR)
    AutoTokenizer.from_pretrained(base_model_id).save_pretrained(MERGED_DIR)

    del model
    gc.collect()
    print(f"Merged model saved to {MERGED_DIR}")
    return MERGED_DIR


# ============================================================
# 4. MAIN
# ============================================================

def main():
    from vllm import LLM, SamplingParams

    # ---------------- data ----------------
    print("Loading GSM8K...")
    dataset = load_dataset("openai/gsm8k", "main", split="test")
    print(f"Original dataset size: {len(dataset)}")

    sample_size = min(SAMPLE_SIZE, len(dataset))
    sample_dataset = dataset.shuffle(seed=SEED).select(range(sample_size))
    print(f"Evaluating {len(sample_dataset)} questions (seed={SEED}).")
    print()

    total_predictions = len(sample_dataset)

    # ---------------- model + prompts ----------------
    model_path = prepare_model_path()

    tokenizer = AutoTokenizer.from_pretrained(base_model_id)

    def build_prompt_ids(question):
        # Render the chat template to text, then tokenize WITHOUT adding special
        # tokens (the template already contains <|begin_of_text|>), so BOS isn't doubled.
        text = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    prompt_ids = [build_prompt_ids(sample_dataset[i]["question"]) for i in range(total_predictions)]

    adapter_line = f"{adapter_id} (merged)" if USE_ADAPTER else "NONE (base model only)"

    print("=" * 60)
    print("STARTING EVALUATION (vLLM)")
    print(f"Model (base)   : {base_model_id}")
    print(f"Adapter        : {adapter_line}")
    print(f"Loading from   : {model_path}")
    print(f"Dataset        : GSM8K (seed={SEED})")
    print(f"Questions      : {total_predictions}")
    print(f"Attempts       : {MAX_ATTEMPTS} per question")
    print(f"Max new tokens : {MAX_NEW_TOKENS}")
    print(f"Chunk size     : {CHUNK_SIZE} questions")
    print("=" * 60)
    print()

    start_time = time.time()

    llm = LLM(
        model=model_path,
        tokenizer=base_model_id,
        dtype=DTYPE,
        tensor_parallel_size=TENSOR_PARALLEL,
        gpu_memory_utilization=GPU_MEM_UTIL,
        max_model_len=MAX_MODEL_LEN,
        seed=SEED,
    )
    load_time = time.time() - start_time

    sampling_params = SamplingParams(
        n=MAX_ATTEMPTS,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        max_tokens=MAX_NEW_TOKENS,
    )

    # ---------------- generation (chunked, with live logs) ----------------
    all_results = {}   # idx -> {"texts": [...], "token_counts": [...]}
    done_count = 0
    correct_count = 0
    pass1_count = 0

    gen_start = time.time()

    for c in range(0, total_predictions, CHUNK_SIZE):
        idxs = list(range(c, min(c + CHUNK_SIZE, total_predictions)))
        requests = [{"prompt_token_ids": prompt_ids[i]} for i in idxs]

        outputs = llm.generate(requests, sampling_params, use_tqdm=True)

        # vLLM returns outputs in the same order as the requests
        for i, out in zip(idxs, outputs):
            comps = sorted(out.outputs, key=lambda o: o.index)
            texts = [o.text for o in comps]
            counts = [len(o.token_ids) for o in comps]
            all_results[i] = {"texts": texts, "token_counts": counts}

            _, actual = parse_gsm8k_solution(sample_dataset[i]["answer"])
            answers = [extract_model_answer(t) for t in texts]
            first_correct = next(
                (k for k, ans in enumerate(answers) if answers_match(ans, actual)),
                None,
            )

            if first_correct is not None:
                verdict = f"CORRECT (Attempt {first_correct + 1})"
                correct_count += 1
                if first_correct == 0:
                    pass1_count += 1
            else:
                verdict = "INCORRECT"

            done_count += 1
            print(
                f"Q#{i + 1} | Real: {actual} | LLM tries: {answers} | {verdict}"
            )

        print(
            f"--- chunk done: {done_count}/{total_predictions} questions | "
            f"Pass@1 so far: {pass1_count}/{done_count} "
            f"({pass1_count / done_count * 100:.1f}%) | "
            f"Pass@{MAX_ATTEMPTS} so far: {correct_count}/{done_count} "
            f"({correct_count / done_count * 100:.1f}%) ---"
        )

    gen_time = time.time() - gen_start
    elapsed_time = time.time() - start_time

    # ---------------- scoring + CSV ----------------
    fieldnames = [
        "question_number",
        "question",
        "actual_answer",
        "actual_solution",
        "our_answer",
        "our_solution",
        "correct_or_not",
        "attempts_used",
        "all_attempts_answers",
    ]

    correct_pass1 = 0
    correct_pass_k = 0
    failed_extractions = 0
    total_generation_tokens = 0

    print()
    print("=" * 60)
    print("FINAL RESULTS (in original question order)")
    print("=" * 60)

    with open(CSV_FILENAME, mode="w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()

        for idx in range(total_predictions):
            item = sample_dataset[idx]
            question_number = idx + 1

            actual_solution, actual_answer = parse_gsm8k_solution(item["answer"])

            res = all_results[idx]
            attempt_texts = res["texts"]
            attempt_answers = [extract_model_answer(t) for t in attempt_texts]
            total_generation_tokens += sum(res["token_counts"])

            # First correct attempt (mimics the original retry loop)
            first_correct = None
            for a_idx, ans in enumerate(attempt_answers):
                if answers_match(ans, actual_answer):
                    first_correct = a_idx
                    break

            is_correct = first_correct is not None

            if is_correct:
                attempts_used = first_correct + 1
                shown_idx = first_correct
                correct_pass_k += 1
                if first_correct == 0:
                    correct_pass1 += 1
            else:
                attempts_used = len(attempt_answers)
                shown_idx = len(attempt_answers) - 1
                if attempt_answers[-1] is None:
                    failed_extractions += 1

            reported_answers = [str(a) for a in attempt_answers[:attempts_used]]
            shown_answer = attempt_answers[shown_idx]
            shown_solution = attempt_texts[shown_idx]

            verdict = (
                f"CORRECT (Attempt {attempts_used})" if is_correct else "INCORRECT"
            )

            print(
                f"[{question_number}/{total_predictions}] "
                f"Real: {actual_answer} | "
                f"Final: {shown_answer} | "
                f"Tries: {reported_answers} | "
                f"{verdict}"
            )

            writer.writerow({
                "question_number": question_number,
                "question": item["question"],
                "actual_answer": actual_answer,
                "actual_solution": actual_solution,
                "our_answer": shown_answer if shown_answer is not None else "N/A",
                "our_solution": shown_solution,
                "correct_or_not": is_correct,
                "attempts_used": attempts_used,
                "all_attempts_answers": " | ".join(reported_answers),
            })

    # ---------------- summary ----------------
    pass1_acc = correct_pass1 / total_predictions * 100
    passk_acc = correct_pass_k / total_predictions * 100
    questions_per_second = (
        total_predictions / elapsed_time if elapsed_time > 0 else 0
    )

    print()
    print("=" * 60)
    print(f"{MODEL_TAG.upper()} MODEL EVALUATION SUMMARY (GSM8K, vLLM)")
    print("=" * 60)
    print(f"Model (base)             : {base_model_id}")
    print(f"Adapter                  : {adapter_line}")
    print(f"Dataset                  : GSM8K (seed={SEED}, n={SAMPLE_SIZE})")
    print(f"Total Evaluated          : {total_predictions}")
    print(f"First-Attempt (Pass@1)   : {correct_pass1} ({pass1_acc:.2f}%)")
    print(f"Any-of-{MAX_ATTEMPTS} (Pass@{MAX_ATTEMPTS})        : {correct_pass_k} ({passk_acc:.2f}%)")
    print(f"Failed Extractions       : {failed_extractions}")
    print(f"Total Time (incl. load)  : {elapsed_time / 60:.2f} minutes")
    print(f"Engine Load Time         : {load_time / 60:.2f} minutes")
    print(f"Generation Time          : {gen_time / 60:.2f} minutes")
    print(f"Questions / Second       : {questions_per_second:.4f}")
    print(f"Generated Tokens         : {total_generation_tokens:,}")
    if gen_time > 0:
        print(f"Generated Tokens / Sec   : {total_generation_tokens / gen_time:.2f}")
    print(f"Saved Results            : {CSV_FILENAME}")
    print("=" * 60)


if __name__ == "__main__":
    main()