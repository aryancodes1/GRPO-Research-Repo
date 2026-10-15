"""
vLLM MATH-500 evaluation. Works for the base model alone or the base model + GRPO
LoRA adapter, controlled by USE_ADAPTER below.

Install first:   pip install vllm peft datasets
Optional:        pip install math-verify    (symbolic answer equivalence fallback)

Same pipeline as the GSM8K script (vLLM engine, merged LoRA cached on disk,
chunked generation with live logs, pass@1 / pass@k, CSV output), with these
MATH-500-specific changes:
  1. Dataset: HuggingFaceH4/MATH-500 (test, 500 problems). Ground truth comes
     from the `answer` column (a LaTeX string), not from parsing "####".
  2. \\boxed{...} extraction uses brace matching, so arbitrarily nested answers
     like \\boxed{\\left( 3, \\frac{\\pi}{2} \\right)} are captured fully.
  3. Answer matching: MATH-style string normalisation (\\dfrac -> \\frac,
     \\left/\\right, \\text{}, units, degrees, $, spaces, ...), then numeric
     comparison, then (if installed) math-verify as a symbolic fallback.
  4. CSV and summary also carry subject / level, with accuracy breakdowns.
"""

import csv
import gc
import os
import re
import time
from collections import defaultdict

from datasets import load_dataset
from transformers import AutoTokenizer


# ============================================================
# 1. CONFIGURATION
# ============================================================

base_model_id = "AryanK123/Llama-3.2-1B-Instruct_SFT_Math-220kv00.04"
adapter_id = "AryanK123/Llama-3.2-1B-GRPO-DeepMath-01-base"

# False -> evaluate ONLY the base model (no adapter loaded)
# True  -> evaluate base model + GRPO LoRA adapter
USE_ADAPTER = True

MODEL_TAG = "grpo" if USE_ADAPTER else "base"
CSV_FILENAME = f"math500_{MODEL_TAG}_evaluations_results.csv"
MERGED_DIR = f"_merged_{MODEL_TAG}_model"   # cache for the merged GRPO weights

DATASET_ID = "HuggingFaceH4/MATH-500"

MAX_NEW_TOKENS = 4096
MAX_ATTEMPTS = 2          # samples per question (pass@MAX_ATTEMPTS)
TEMPERATURE = 0.7
TOP_P = 0.9
SEED = 42
SAMPLE_SIZE = 500         # MATH-500 has exactly 500 problems

CHUNK_SIZE = 100          # questions per vLLM call (live logs after each chunk).
                          # Set >= SAMPLE_SIZE for max throughput (logs only at end).

# Use math-verify (if installed) as a last-resort symbolic equivalence check
# after string / numeric matching fails. Slightly more lenient than strict match.
USE_MATH_VERIFY = True

# vLLM engine settings
DTYPE = "float16"         # T4/V100 need float16; use "bfloat16" on A100/L4/H100
TENSOR_PARALLEL = 1
GPU_MEM_UTIL = 0.9
MAX_MODEL_LEN = MAX_NEW_TOKENS + 1024     # prompt + generation budget

SYSTEM_PROMPT = (
    "You are a mathematical reasoning assistant. First, think through your steps "
    "carefully between <think> and </think> tags. Then, provide your final response "
    "and enclose the final answer inside \\boxed{}."
)


# ============================================================
# 2. ANSWER PARSING
# ============================================================

def extract_model_answer(text):
    """
    Extract the content of the LAST \\boxed{...} (or \\fbox{...}), matching
    braces properly so nested LaTeX is captured in full.
    """
    if text is None:
        return None

    idx = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if idx < 0:
        return None

    # "\boxed 5" style (no braces)
    after = text[idx:]
    if after.startswith("\\boxed "):
        return after[len("\\boxed "):].split("$")[0].strip() or None

    brace_start = text.find("{", idx)
    if brace_start < 0:
        return None

    depth = 0
    for j in range(brace_start, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[brace_start + 1:j].strip()

    return None  # unbalanced braces (e.g. generation cut off mid-answer)


# ---- MATH-style normalisation (after Hendrycks et al.) ----

def _fix_fracs(string):
    substrs = string.split("\\frac")
    new_str = substrs[0]
    for substr in substrs[1:]:
        new_str += "\\frac"
        if len(substr) > 0 and substr[0] == "{":
            new_str += substr
        else:
            if len(substr) < 2:
                return string
            a, b = substr[0], substr[1]
            if b != "{":
                new_str += "{" + a + "}{" + b + "}" + substr[2:]
            else:
                new_str += "{" + a + "}" + b + substr[2:]
    return new_str


def _fix_a_slash_b(string):
    parts = string.split("/")
    if len(parts) != 2:
        return string
    try:
        a, b = int(parts[0]), int(parts[1])
        return "\\frac{" + str(a) + "}{" + str(b) + "}"
    except ValueError:
        return string


def _fix_sqrt(string):
    return re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", string)


def _remove_right_units(string):
    if "\\text{ " in string:
        return string.split("\\text{ ")[0]
    return string


def normalize_answer(string):
    if string is None:
        return None

    string = str(string).strip()
    string = string.replace("\n", "").replace("\\!", "")
    string = string.replace("\\\\", "\\")
    string = string.replace("tfrac", "frac").replace("dfrac", "frac")
    string = string.replace("\\left", "").replace("\\right", "")
    string = string.replace("^{\\circ}", "").replace("^\\circ", "")
    string = string.replace("\\$", "").replace("$", "")
    string = _remove_right_units(string)
    string = string.replace("\\%", "").replace("%", "")
    string = re.sub(r"\\(?:text|mbox|textbf|mathrm|mathbf)\{([^{}]*)\}", r"\1", string)
    string = string.replace(" .", " 0.").replace("{.", "{0.")
    if string.startswith("."):
        string = "0" + string

    # "x = 5" -> "5" (only for short left-hand sides like x, y, k)
    if len(string.split("=")) == 2 and len(string.split("=")[0].strip()) <= 2:
        string = string.split("=")[1]

    string = _fix_sqrt(string)
    string = string.replace(" ", "")
    string = _fix_fracs(string)
    if string == "0.5":
        string = "\\frac{1}{2}"
    string = _fix_a_slash_b(string)

    # thousands separators: 1,000 -> 1000 (leaves tuples like (1,2) alone)
    string = re.sub(r"(\d),(\d{3})(?!\d)", r"\1\2", string)
    string = string.rstrip(".")
    return string


def to_number(s):
    """Float if the (normalised) string is a plain number / simple fraction, else None."""
    if s is None:
        return None
    s = normalize_answer(s)

    m = re.fullmatch(r"(-?)\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", s)
    if m:
        try:
            val = float(m.group(2)) / float(m.group(3))
            return -val if m.group(1) == "-" else val
        except ZeroDivisionError:
            return None

    if re.fullmatch(r"-?\d+(?:\.\d+)?", s):
        return float(s)

    return None


_math_verify = None
if USE_MATH_VERIFY:
    try:
        from math_verify import parse as _mv_parse, verify as _mv_verify
        _math_verify = (_mv_parse, _mv_verify)
    except ImportError:
        print("math-verify not installed; using string/numeric matching only "
              "(pip install math-verify to enable the symbolic fallback).")


def answers_match(pred, gt):
    """True if the predicted answer equals the ground truth."""
    if pred is None or gt is None:
        return False

    if pred.strip() == gt.strip():
        return True

    np_, ng = normalize_answer(pred), normalize_answer(gt)
    if np_ == ng:
        return True

    pf, gf = to_number(pred), to_number(gt)
    if pf is not None and gf is not None:
        return abs(pf - gf) <= 1e-6 * max(1.0, abs(gf))

    if _math_verify is not None:
        parse, verify = _math_verify
        try:
            return bool(verify(parse(f"${gt}$"), parse(f"${pred}$")))
        except Exception:
            return False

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
    print("Loading MATH-500...")
    dataset = load_dataset(DATASET_ID, split="test")
    print(f"Original dataset size: {len(dataset)}")

    sample_size = min(SAMPLE_SIZE, len(dataset))
    sample_dataset = dataset.shuffle(seed=SEED).select(range(sample_size))
    print(f"Evaluating {len(sample_dataset)} problems (seed={SEED}).")
    print()

    total_predictions = len(sample_dataset)

    # ---------------- model + prompts ----------------
    model_path = prepare_model_path()

    tokenizer = AutoTokenizer.from_pretrained(base_model_id)

    def build_prompt_ids(question):
        text = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    prompt_ids = [build_prompt_ids(sample_dataset[i]["problem"]) for i in range(total_predictions)]

    adapter_line = f"{adapter_id} (merged)" if USE_ADAPTER else "NONE (base model only)"

    print("=" * 60)
    print("STARTING EVALUATION (vLLM, MATH-500)")
    print(f"Model (base)   : {base_model_id}")
    print(f"Adapter        : {adapter_line}")
    print(f"Loading from   : {model_path}")
    print(f"Dataset        : {DATASET_ID} (seed={SEED})")
    print(f"Questions      : {total_predictions}")
    print(f"Attempts       : {MAX_ATTEMPTS} per question")
    print(f"Max new tokens : {MAX_NEW_TOKENS}")
    print(f"Chunk size     : {CHUNK_SIZE} questions")
    print(f"math-verify    : {'on' if _math_verify else 'off'}")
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

        for i, out in zip(idxs, outputs):
            comps = sorted(out.outputs, key=lambda o: o.index)
            texts = [o.text for o in comps]
            counts = [len(o.token_ids) for o in comps]
            all_results[i] = {"texts": texts, "token_counts": counts}

            actual = sample_dataset[i]["answer"]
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
            print(f"Q#{i + 1} | Real: {actual} | LLM tries: {answers} | {verdict}")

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
        "unique_id",
        "subject",
        "level",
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

    by_level = defaultdict(lambda: [0, 0, 0])     # level   -> [total, pass1, passk]
    by_subject = defaultdict(lambda: [0, 0, 0])   # subject -> [total, pass1, passk]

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

            actual_answer = item["answer"]
            actual_solution = item["solution"]

            res = all_results[idx]
            attempt_texts = res["texts"]
            attempt_answers = [extract_model_answer(t) for t in attempt_texts]
            total_generation_tokens += sum(res["token_counts"])

            first_correct = None
            for a_idx, ans in enumerate(attempt_answers):
                if answers_match(ans, actual_answer):
                    first_correct = a_idx
                    break

            is_correct = first_correct is not None

            level_key = f"Level {item['level']}"
            subject_key = item["subject"]
            by_level[level_key][0] += 1
            by_subject[subject_key][0] += 1

            if is_correct:
                attempts_used = first_correct + 1
                shown_idx = first_correct
                correct_pass_k += 1
                by_level[level_key][2] += 1
                by_subject[subject_key][2] += 1
                if first_correct == 0:
                    correct_pass1 += 1
                    by_level[level_key][1] += 1
                    by_subject[subject_key][1] += 1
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
                "unique_id": item.get("unique_id", ""),
                "subject": item["subject"],
                "level": item["level"],
                "question": item["problem"],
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
    print(f"{MODEL_TAG.upper()} MODEL EVALUATION SUMMARY (MATH-500, vLLM)")
    print("=" * 60)
    print(f"Model (base)             : {base_model_id}")
    print(f"Adapter                  : {adapter_line}")
    print(f"Dataset                  : {DATASET_ID} (seed={SEED}, n={sample_size})")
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

    def print_breakdown(title, table):
        print("-" * 60)
        print(title)
        for key in sorted(table):
            total, p1, pk = table[key]
            print(
                f"  {key:<28} n={total:<4} "
                f"Pass@1 {p1 / total * 100:5.1f}% | "
                f"Pass@{MAX_ATTEMPTS} {pk / total * 100:5.1f}%"
            )

    print_breakdown("By difficulty level:", by_level)
    print_breakdown("By subject:", by_subject)
    print("=" * 60)


if __name__ == "__main__":
    main()