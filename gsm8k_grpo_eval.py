"""
Faster HF-transformers GSM8K evaluation. Works for the base model alone or
the base model + GRPO LoRA adapter, controlled by USE_ADAPTER below.

Speedups over the original script:
  1. LoRA adapter (if used) merged into the base weights
  2. Prompts sorted by length (less padding, similar finish times per batch)
  3. Bigger batches
  4. All attempts generated together with num_return_sequences (no retry rounds)
  5. Per-sequence early stop once a final \\boxed{...} appears after </think>
  6. Data parallelism: one thread + full model copy per GPU (e.g. Kaggle T4 x2)
  7. Live per-question logs (real answer vs LLM answers, correct/incorrect) after every batch
"""

import csv
import os
import pickle
import re
import time

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

base_model_id = "AryanK123/Llama-3.2-1B-Instruct_SFT_Math-220kv00.04"
adapter_id = "AryanK123/Llama-3.2-1B-GRPO-DeepMath-01-berta"

# False -> evaluate ONLY the base model (no adapter loaded)
# True  -> evaluate base model + GRPO LoRA adapter
USE_ADAPTER = False

MODEL_TAG = "grpo" if USE_ADAPTER else "base"
CSV_FILENAME = f"gsm8k_{MODEL_TAG}_evaluation_results.csv"

MAX_NEW_TOKENS = 4096
MAX_ATTEMPTS = 2          # samples per question (pass@MAX_ATTEMPTS)
BATCH_SIZE = 4            # questions per batch (x MAX_ATTEMPTS sequences)
TEMPERATURE = 0.7
SEED = 42
SAMPLE_SIZE = 100

NUM_GPUS = torch.cuda.device_count()   # set to 1 to force single-GPU

EARLY_STOP_ON_BOXED = True    # stop a sequence once \boxed{...} appears after </think>
STOP_CHECK_EVERY = 4          # check stop condition every N generated tokens
STOP_TAIL_TOKENS = 256        # how many trailing generated tokens to inspect

SYSTEM_PROMPT = (
    "You are a mathematical reasoning assistant. First, think through your steps "
    "carefully between <think> and </think> tags. Then, provide your final response "
    "and enclose the final answer inside \\boxed{}."
)

BOXED_RE = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")


# ============================================================
# 2. ANSWER PARSING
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
# 3. EARLY-STOP CRITERIA
# ============================================================

class BoxedAfterThinkStop(StoppingCriteria):
    """
    Marks a sequence as finished once its generated text contains a complete
    \\boxed{...} located after a closing </think>. Only generated tokens are
    inspected (the system prompt itself mentions </think>).

    If the model never emits </think> this never fires, so it can only cost
    time, never change an answer.
    """

    def __init__(self, tokenizer, prompt_len, check_every, tail_tokens):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.check_every = check_every
        self.tail_tokens = tail_tokens
        self.done = None

    def __call__(self, input_ids, scores, **kwargs):
        batch = input_ids.shape[0]

        if self.done is None:
            self.done = torch.zeros(batch, dtype=torch.bool, device=input_ids.device)

        gen_len = input_ids.shape[1] - self.prompt_len

        if gen_len > 0 and gen_len % self.check_every == 0:
            start = max(self.prompt_len, input_ids.shape[1] - self.tail_tokens)
            tails = self.tokenizer.batch_decode(
                input_ids[:, start:], skip_special_tokens=True
            )
            for i, tail in enumerate(tails):
                if self.done[i]:
                    continue
                idx = tail.rfind("</think>")
                if idx != -1 and BOXED_RE.search(tail, idx):
                    self.done[i] = True

        return self.done.clone()


# ============================================================
# 4. WORKER (one per GPU)
# ============================================================

def worker(rank, num_workers, shards, out_dir):
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)
    torch.manual_seed(SEED + rank)

    my_items = shards[rank]  # list of (original_index, question, actual_answer)

    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # bf16 on Ampere+, fp16 on T4/V100
    use_bf16 = torch.cuda.get_device_capability(rank)[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    if rank == 0:
        print(f"Loading model on {num_workers} GPU(s), dtype={dtype}...")

    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=dtype,
        attn_implementation="sdpa",
    ).to(device)

    if USE_ADAPTER:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_id)
        model = model.merge_and_unload()   # bake LoRA into the weights

    model.eval()
    model.config.use_cache = True

    if rank == 0:
        if USE_ADAPTER:
            print("GRPO model loaded and adapter merged.")
        else:
            print("Base model loaded (no adapter).")

    results = {}   # original_index -> {"texts": [...], "token_counts": [...]}

    # live-accuracy counters for this GPU
    done_count = 0
    correct_count = 0
    pass1_count = 0

    batch_ranges = range(0, len(my_items), BATCH_SIZE)
    iterator = (
        tqdm(batch_ranges, desc="Evaluating (GPU0)") if rank == 0 else batch_ranges
    )

    gen_start = time.time()

    for b in iterator:
        batch = my_items[b : b + BATCH_SIZE]

        batch_messages = [
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ]
            for _, question, _ in batch
        ]

        inputs = tokenizer.apply_chat_template(
            batch_messages,
            tokenize=True,
            add_generation_prompt=True,
            padding=True,
            return_tensors="pt",
            return_dict=True,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        prompt_len = inputs["input_ids"].shape[1]

        stopping = None
        if EARLY_STOP_ON_BOXED:
            stopping = StoppingCriteriaList([
                BoxedAfterThinkStop(
                    tokenizer,
                    prompt_len,
                    STOP_CHECK_EVERY,
                    STOP_TAIL_TOKENS,
                )
            ])

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                temperature=TEMPERATURE,
                num_return_sequences=MAX_ATTEMPTS,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                stopping_criteria=stopping,
            )

        # outputs: (len(batch) * MAX_ATTEMPTS, seq_len); the attempts for
        # prompt i are rows i*MAX_ATTEMPTS ... (i+1)*MAX_ATTEMPTS - 1
        for i, (orig_idx, _, actual) in enumerate(batch):
            texts, counts = [], []
            for a in range(MAX_ATTEMPTS):
                gen_ids = outputs[i * MAX_ATTEMPTS + a][prompt_len:]
                counts.append(int((gen_ids != tokenizer.pad_token_id).sum().item()))
                texts.append(tokenizer.decode(gen_ids, skip_special_tokens=True))
            results[orig_idx] = {"texts": texts, "token_counts": counts}

            # ---------------- live per-question log ----------------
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

            tqdm.write(
                f"[GPU{rank}] Q#{orig_idx + 1} | "
                f"Real: {actual} | "
                f"LLM tries: {answers} | "
                f"{verdict}"
            )

        # ---------------- per-batch running accuracy ----------------
        tqdm.write(
            f"[GPU{rank}] --- batch done: {done_count}/{len(my_items)} questions | "
            f"Pass@1 so far: {pass1_count}/{done_count} "
            f"({pass1_count / done_count * 100:.1f}%) | "
            f"Pass@{MAX_ATTEMPTS} so far: {correct_count}/{done_count} "
            f"({correct_count / done_count * 100:.1f}%) ---"
        )

    gen_time = time.time() - gen_start

    with open(os.path.join(out_dir, f"results_rank{rank}.pkl"), "wb") as f:
        pickle.dump({"results": results, "gen_time": gen_time}, f)


# ============================================================
# 5. MAIN
# ============================================================

def main():
    print("=" * 60)
    print("GPU INFORMATION")
    print("=" * 60)
    if NUM_GPUS == 0:
        raise RuntimeError("CUDA not available - this script needs at least one GPU.")
    for g in range(NUM_GPUS):
        print(
            f"GPU {g}: {torch.cuda.get_device_name(g)} | "
            f"{torch.cuda.get_device_properties(g).total_memory / 1024**3:.2f} GB"
        )
    print()

    # ---------------- data ----------------
    print("Loading GSM8K...")
    dataset = load_dataset("openai/gsm8k", "main", split="test")
    print(f"Original dataset size: {len(dataset)}")

    sample_size = min(SAMPLE_SIZE, len(dataset))
    sample_dataset = dataset.shuffle(seed=SEED).select(range(sample_size))
    print(f"Evaluating {len(sample_dataset)} questions (seed={SEED}).")
    print()

    total_predictions = len(sample_dataset)

    # ---------------- sort by prompt length, shard across GPUs ----------------
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)

    # (original_index, question, ground-truth final answer)
    items = [
        (
            i,
            sample_dataset[i]["question"],
            parse_gsm8k_solution(sample_dataset[i]["answer"])[1],
        )
        for i in range(total_predictions)
    ]

    def prompt_length(question):
        return len(
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                ],
                tokenize=True,
                add_generation_prompt=True,
            )
        )

    # Longest first: any OOM shows up immediately, and padding stays minimal.
    items.sort(key=lambda x: prompt_length(x[1]), reverse=True)

    num_workers = max(1, min(NUM_GPUS, total_predictions))
    shards = [items[r::num_workers] for r in range(num_workers)]   # interleaved = balanced

    adapter_line = f"{adapter_id} (merged)" if USE_ADAPTER else "NONE (base model only)"

    print("=" * 60)
    print("STARTING EVALUATION")
    print(f"Model (base)   : {base_model_id}")
    print(f"Adapter        : {adapter_line}")
    print(f"Dataset        : GSM8K (seed={SEED})")
    print(f"Questions      : {total_predictions}")
    print(f"GPUs used      : {num_workers}")
    print(f"Batch size     : {BATCH_SIZE} questions x {MAX_ATTEMPTS} attempts")
    print(f"Max new tokens : {MAX_NEW_TOKENS}")
    print(f"Early stop     : {EARLY_STOP_ON_BOXED}")
    print("=" * 60)
    print()

    out_dir = f"_eval_tmp_{MODEL_TAG}"   # separate folder so base/grpo runs don't clash
    os.makedirs(out_dir, exist_ok=True)

    start_time = time.time()

    from concurrent.futures import ThreadPoolExecutor

    if num_workers == 1:
        worker(0, 1, shards, out_dir)
    else:
        with ThreadPoolExecutor(max_workers=num_workers) as ex:
            futures = [
                ex.submit(worker, r, num_workers, shards, out_dir)
                for r in range(num_workers)
            ]
            for f in futures:
                f.result()   # re-raises any error from a worker thread

    elapsed_time = time.time() - start_time

    # ---------------- gather ----------------
    all_results = {}
    gen_times = []
    for r in range(num_workers):
        with open(os.path.join(out_dir, f"results_rank{r}.pkl"), "rb") as f:
            data = pickle.load(f)
        all_results.update(data["results"])
        gen_times.append(data["gen_time"])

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
    print(f"{MODEL_TAG.upper()} MODEL EVALUATION SUMMARY (GSM8K, fast HF)")
    print("=" * 60)
    print(f"Model (base)             : {base_model_id}")
    print(f"Adapter                  : {adapter_line}")
    print(f"Dataset                  : GSM8K (seed={SEED}, n={SAMPLE_SIZE})")
    print(f"Total Evaluated          : {total_predictions}")
    print(f"GPUs used                : {num_workers}")
    print(f"First-Attempt (Pass@1)   : {correct_pass1} ({pass1_acc:.2f}%)")
    print(f"Any-of-{MAX_ATTEMPTS} (Pass@{MAX_ATTEMPTS})        : {correct_pass_k} ({passk_acc:.2f}%)")
    print(f"Failed Extractions       : {failed_extractions}")
    print(f"Total Time (incl. load)  : {elapsed_time / 60:.2f} minutes")
    print(f"Generation Time (max GPU): {max(gen_times) / 60:.2f} minutes")
    print(f"Questions / Second       : {questions_per_second:.4f}")
    print(f"Generated Tokens         : {total_generation_tokens:,}")
    if max(gen_times) > 0:
        print(f"Generated Tokens / Sec   : {total_generation_tokens / max(gen_times):.2f}")
    print(f"Saved Results            : {CSV_FILENAME}")
    print("=" * 60)