"""
Faster HF-transformers MATH-500 evaluation (samples SAMPLE_SIZE problems).
Works for the base model alone or the base model + GRPO LoRA adapter,
controlled by USE_ADAPTER below.

Same speedups as the GSM8K script:
  1. LoRA adapter (if used) merged into the base weights
  2. Prompts sorted by length (less padding)
  3. All attempts generated together with num_return_sequences
  4. Per-sequence early stop once a final \\boxed{...} appears after </think>
  5. Data parallelism: one thread + full model copy per GPU (e.g. Kaggle T4 x2)
  6. Live per-question logs after every batch

MATH-500 answers are LaTeX expressions, so this version uses:
  - brace-balanced \\boxed{...} extraction (handles \\frac{a}{b}, nested braces)
  - answer normalization + numeric fallback for equivalence checking
"""

import csv
import os
import pickle
import re
import time
from collections import defaultdict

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
CSV_FILENAME = f"math500_{MODEL_TAG}_evaluation_results.csv"

DATASET_ID = "HuggingFaceH4/MATH-500"
DATASET_SPLIT = "test"

# Only sample problems whose reference `solution` text is shorter than this
# many tokens (measured with the model's tokenizer).
MAX_SOLUTION_TOKENS = 4096

MAX_NEW_TOKENS = 4096
MAX_ATTEMPTS = 2          # samples per problem (pass@MAX_ATTEMPTS)
BATCH_SIZE = 4            # problems per batch (x MAX_ATTEMPTS sequences)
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


# ============================================================
# 2. ANSWER EXTRACTION + NORMALIZATION
# ============================================================

BOXED_TOKEN = "\\boxed{"


def extract_all_boxed(text):
    """Return contents of every COMPLETE \\boxed{...} in text (brace-balanced)."""
    results = []
    start = 0
    while True:
        i = text.find(BOXED_TOKEN, start)
        if i == -1:
            break
        j = i + len(BOXED_TOKEN)
        depth = 1
        while j < len(text) and depth > 0:
            c = text[j]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            j += 1
        if depth == 0:
            results.append(text[i + len(BOXED_TOKEN) : j - 1])
        start = i + len(BOXED_TOKEN)
    return results


def extract_model_answer(text):
    """Last complete \\boxed{...} answer, or None."""
    boxed = extract_all_boxed(text)
    return boxed[-1].strip() if boxed else None


def normalize_answer(s):
    """Light LaTeX normalization so equivalent answers compare equal."""
    if s is None:
        return None

    s = str(s).strip()

    # drop a trailing unit written as \text{ cm }, \mbox{ units } after a number
    m = re.match(r"^(.*?\d.*?)\s*\\(?:text|mbox)\{\s*[A-Za-z .^/0-9]+\}\s*(\^\d)?$", s)
    if m:
        s = m.group(1)

    s = s.replace("\n", "")
    for junk in ["\\!", "\\,", "\\;", "\\:", "\\ ", "\\left", "\\right", "\\displaystyle"]:
        s = s.replace(junk, "")
    s = s.replace("dfrac", "frac").replace("tfrac", "frac")
    s = s.replace("^\\circ", "").replace("^{\\circ}", "").replace("°", "")
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\%", "").replace("%", "")

    # unwrap \text{...}, \mbox{...}, \textbf{...}
    s = re.sub(r"\\(?:text|mbox|textbf|mathrm)\{([^{}]*)\}", r"\1", s)

    # "x = 5" -> "5" (single equals only)
    if s.count("=") == 1 and re.match(r"^[A-Za-z]\w*\s*=", s):
        s = s.split("=")[1]

    s = s.strip()

    # thousands separators: 1,000 -> 1000 (only for plain numbers)
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")

    # \frac12 -> \frac{1}{2},  \sqrt2 -> \sqrt{2}
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", s)

    # a/b -> \frac{a}{b} for plain integers
    m = re.fullmatch(r"(-?\d+)/(\d+)", s)
    if m:
        s = f"\\frac{{{m.group(1)}}}{{{m.group(2)}}}"

    s = s.replace(" ", "")
    s = s.rstrip(".")

    if s.startswith("."):
        s = "0" + s

    return s


def to_float(s):
    """Parse plain numbers and simple \\frac{a}{b} (optionally negative)."""
    if s is None:
        return None
    try:
        return float(s)
    except ValueError:
        pass
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", s)
    if m:
        try:
            val = float(m.group(2)) / float(m.group(3))
            return -val if m.group(1) == "-" else val
        except (ValueError, ZeroDivisionError):
            return None
    return None


def is_equiv(pred, gt):
    """True if predicted and ground-truth answers are equivalent."""
    if pred is None or gt is None:
        return False

    p, g = normalize_answer(pred), normalize_answer(gt)
    if p == g:
        return True

    pf, gf = to_float(p), to_float(g)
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
                if idx != -1 and extract_all_boxed(tail[idx:]):
                    self.done[i] = True

        return self.done.clone()


# ============================================================
# 4. WORKER (one per GPU)
# ============================================================

def worker(rank, num_workers, shards, out_dir):
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)
    torch.manual_seed(SEED + rank)

    my_items = shards[rank]  # list of (original_index, problem, actual_answer, level)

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
                {"role": "user", "content": problem},
            ]
            for _, problem, _, _ in batch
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
        for i, (orig_idx, _, actual, level) in enumerate(batch):
            texts, counts = [], []
            for a in range(MAX_ATTEMPTS):
                gen_ids = outputs[i * MAX_ATTEMPTS + a][prompt_len:]
                counts.append(int((gen_ids != tokenizer.pad_token_id).sum().item()))
                texts.append(tokenizer.decode(gen_ids, skip_special_tokens=True))
            results[orig_idx] = {"texts": texts, "token_counts": counts}

            # ---------------- live per-problem log ----------------
            answers = [extract_model_answer(t) for t in texts]
            first_correct = next(
                (k for k, ans in enumerate(answers) if is_equiv(ans, actual)),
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
                f"[GPU{rank}] Q#{orig_idx + 1} (L{level}) | "
                f"Real: {actual} | "
                f"LLM tries: {answers} | "
                f"{verdict}"
            )

        # ---------------- per-batch running accuracy ----------------
        tqdm.write(
            f"[GPU{rank}] --- batch done: {done_count}/{len(my_items)} problems | "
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
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)

    print("Loading MATH-500...")
    dataset = load_dataset(DATASET_ID, split=DATASET_SPLIT)
    print(f"Original dataset size: {len(dataset)}")

    # Keep only problems whose reference solution (the `solution` column)
    # is shorter than MAX_SOLUTION_TOKENS tokens.
    solution_lengths = [
        len(ids)
        for ids in tokenizer(dataset["solution"], add_special_tokens=False)["input_ids"]
    ]
    keep_indices = [
        i for i, n in enumerate(solution_lengths) if n < MAX_SOLUTION_TOKENS
    ]
    dataset = dataset.select(keep_indices)
    print(
        f"After filtering (solution < {MAX_SOLUTION_TOKENS} tokens): "
        f"{len(dataset)} problems remain "
        f"(longest kept solution: {max(solution_lengths[i] for i in keep_indices)} tokens)"
    )

    sample_size = min(SAMPLE_SIZE, len(dataset))
    sample_dataset = dataset.shuffle(seed=SEED).select(range(sample_size))
    print(f"Evaluating {len(sample_dataset)} problems (seed={SEED}).")
    print()

    total_predictions = len(sample_dataset)

    # ---------------- sort by prompt length, shard across GPUs ----------------

    # (original_index, problem, ground-truth answer, level)
    items = [
        (
            i,
            sample_dataset[i]["problem"],
            sample_dataset[i]["answer"],
            sample_dataset[i]["level"],
        )
        for i in range(total_predictions)
    ]

    def prompt_length(problem):
        return len(
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": problem},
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
    print(f"Dataset        : {DATASET_ID} (seed={SEED})")
    print(f"Problems       : {total_predictions}")
    print(f"GPUs used      : {num_workers}")
    print(f"Batch size     : {BATCH_SIZE} problems x {MAX_ATTEMPTS} attempts")
    print(f"Max new tokens : {MAX_NEW_TOKENS}")
    print(f"Early stop     : {EARLY_STOP_ON_BOXED}")
    print("=" * 60)
    print()

    out_dir = f"_eval_tmp_math500_{MODEL_TAG}"   # separate folder per run type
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

    by_level = defaultdict(lambda: {"n": 0, "pass1": 0, "passk": 0})

    print()
    print("=" * 60)
    print("FINAL RESULTS (in original problem order)")
    print("=" * 60)

    with open(CSV_FILENAME, mode="w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()

        for idx in range(total_predictions):
            item = sample_dataset[idx]
            question_number = idx + 1

            actual_answer = item["answer"]
            actual_solution = item["solution"]
            level = item["level"]

            res = all_results[idx]
            attempt_texts = res["texts"]
            attempt_answers = [extract_model_answer(t) for t in attempt_texts]
            total_generation_tokens += sum(res["token_counts"])

            # First correct attempt (mimics a retry loop)
            first_correct = None
            for a_idx, ans in enumerate(attempt_answers):
                if is_equiv(ans, actual_answer):
                    first_correct = a_idx
                    break

            is_correct = first_correct is not None

            by_level[level]["n"] += 1

            if is_correct:
                attempts_used = first_correct + 1
                shown_idx = first_correct
                correct_pass_k += 1
                by_level[level]["passk"] += 1
                if first_correct == 0:
                    correct_pass1 += 1
                    by_level[level]["pass1"] += 1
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
                f"[{question_number}/{total_predictions}] (L{level}) "
                f"Real: {actual_answer} | "
                f"Final: {shown_answer} | "
                f"Tries: {reported_answers} | "
                f"{verdict}"
            )

            writer.writerow({
                "question_number": question_number,
                "unique_id": item.get("unique_id", ""),
                "subject": item.get("subject", ""),
                "level": level,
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
    print(f"{MODEL_TAG.upper()} MODEL EVALUATION SUMMARY (MATH-500, fast HF)")
    print("=" * 60)
    print(f"Model (base)             : {base_model_id}")
    print(f"Adapter                  : {adapter_line}")
    print(f"Dataset                  : {DATASET_ID} (seed={SEED}, n={SAMPLE_SIZE})")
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
    print("-" * 60)
    print("Accuracy by difficulty level:")
    for lvl in sorted(by_level):
        d = by_level[lvl]
        print(
            f"  Level {lvl}: n={d['n']:>3} | "
            f"Pass@1 {d['pass1'] / d['n'] * 100:5.1f}% | "
            f"Pass@{MAX_ATTEMPTS} {d['passk'] / d['n'] * 100:5.1f}%"
        )
    print("-" * 60)
    print(f"Saved Results            : {CSV_FILENAME}")
    print("=" * 60)