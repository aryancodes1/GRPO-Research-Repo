import csv
import re
import time
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm


# ============================================================
# 1. CONFIGURATION
# ============================================================

# The model being evaluated, with no adapter attached.
# Swap this for "meta-llama/Llama-3.2-1B-Instruct" if you want
# the untuned instruct model as the baseline instead.
model_id = "AryanK123/Llama-3.2-1B-Instruct_SFT_Math-220kv00.04"

CSV_FILENAME = "math500_base_evaluation_results.csv"

MAX_NEW_TOKENS = 4096

MAX_ATTEMPTS = 2

BATCH_SIZE = 4

TEMPERATURE = 0.7

MAX_INPUT_TOKENS = 100

SEED = 42


# ============================================================
# 2. GPU INFORMATION
# ============================================================

print("=" * 60)
print("GPU INFORMATION")
print("=" * 60)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print(
        f"VRAM: "
        f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
    )
else:
    print("WARNING: CUDA not available!")

print()


# ============================================================
# 3. TOKENIZER
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(model_id)

# Required for batching
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Left padding is preferable for causal LM generation
tokenizer.padding_side = "left"


# ============================================================
# 4. LOAD MODEL
# ============================================================

print("Loading base model...")

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    device_map="auto",
    attn_implementation="sdpa",
)

model.eval()

# Enable KV cache
model.config.use_cache = True

print("Base model loaded.")
print()


# ============================================================
# 5. LOAD MATH-500
# ============================================================

print("Loading MATH-500...")

dataset = load_dataset(
    "HuggingFaceH4/MATH-500",
    split="test"
)

print(f"Original dataset size: {len(dataset)}")


# ============================================================
# 6. ANSWER NORMALIZATION
# ============================================================

def normalize_answer(answer_str):
    if answer_str is None:
        return None

    ans = answer_str.strip()

    # Remove boxed wrapper
    if ans.startswith("\\boxed{") and ans.endswith("}"):
        ans = ans[7:-1].strip()

    # Basic normalization
    ans = (
        ans.replace("$", "")
           .replace(" ", "")
           .replace("\n", "")
           .replace("\r", "")
    )

    return ans


# ============================================================
# 7. MODEL ANSWER EXTRACTION
# ============================================================

def extract_model_answer(text):
    """
    Extract the last \\boxed{...} answer.

    Handles simple nested braces reasonably well.
    """

    matches = re.findall(
        r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}",
        text
    )

    if matches:
        return normalize_answer(matches[-1])

    return None


# ============================================================
# 8. FILTER DATASET
# ============================================================

def is_valid_integer_problem(example):

    # Problem length
    tokenized_length = len(
        tokenizer.encode(
            example["problem"],
            add_special_tokens=False
        )
    )

    if tokenized_length > MAX_INPUT_TOKENS:
        return False

    # Ground truth answer
    ans = normalize_answer(
        example.get("answer", "")
    )

    if not ans:
        return False

    # Only integer answers
    return bool(
        re.fullmatch(r"-?\d+", ans)
    )


print("Filtering dataset...")

filtered_dataset = dataset.filter(
    is_valid_integer_problem
)

print(
    f"Valid problems "
    f"(<= {MAX_INPUT_TOKENS} input tokens + integer answer): "
    f"{len(filtered_dataset)} / {len(dataset)}"
)


# ============================================================
# 9. SAMPLE DATA
# ============================================================

sample_size = min(
    100,
    len(filtered_dataset)
)

sample_dataset = (
    filtered_dataset
    .shuffle(seed=SEED)
    .select(range(sample_size))
)

print(f"Evaluating {len(sample_dataset)} questions.")
print()


# ============================================================
# 10. SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = (
    "You are a mathematical reasoning assistant. "
    "Think through the problem carefully between <think> "
    "and </think> tags. Then provide the final answer "
    "inside \\boxed{}."
)


# ============================================================
# 11. CSV SETUP
# ============================================================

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

csv_file = open(
    CSV_FILENAME,
    mode="w",
    newline="",
    encoding="utf-8"
)

writer = csv.DictWriter(
    csv_file,
    fieldnames=fieldnames
)

writer.writeheader()


# ============================================================
# 12. METRICS
# ============================================================

correct_pass1 = 0
correct_pass2 = 0

total_predictions = len(sample_dataset)

failed_extractions = 0

total_generation_tokens = 0

start_time = time.time()


# ============================================================
# 13. GENERATION FUNCTION
# ============================================================

def generate_batch(batch_items):

    batch_messages = []

    for item in batch_items:

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": item["problem"],
            }
        ]

        batch_messages.append(messages)

    # Tokenize entire batch
    inputs = tokenizer.apply_chat_template(
        batch_messages,
        tokenize=True,
        add_generation_prompt=True,
        padding=True,
        return_tensors="pt",
        return_dict=True,
    )

    # Move to GPU
    inputs = {
        k: v.to(model.device)
        for k, v in inputs.items()
    }

    input_length = inputs["input_ids"].shape[1]

    # --------------------------------------------------------
    # GENERATION
    # --------------------------------------------------------

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,

            max_new_tokens=MAX_NEW_TOKENS,

            do_sample=True,
            temperature=TEMPERATURE,

            use_cache=True,

            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,

            # Avoid unnecessary generation length issues
            return_dict_in_generate=False,
        )

    # --------------------------------------------------------
    # Decode each generated answer
    # --------------------------------------------------------

    generated_texts = []

    for i in range(len(batch_items)):

        generated_ids = outputs[i][input_length:]

        text = tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
        )

        generated_texts.append(text)

    return generated_texts


# ============================================================
# 14. EVALUATION LOOP
# ============================================================

print("=" * 60)
print(
    f"STARTING EVALUATION"
)
print(
    f"Model          : {model_id}"
)
print(
    f"Questions      : {total_predictions}"
)
print(
    f"Batch size     : {BATCH_SIZE}"
)
print(
    f"Max attempts   : {MAX_ATTEMPTS}"
)
print(
    f"Max new tokens : {MAX_NEW_TOKENS}"
)
print("=" * 60)
print()


# ------------------------------------------------------------
# Process questions in batches
# ------------------------------------------------------------

for batch_start in tqdm(
    range(0, total_predictions, BATCH_SIZE),
    desc="Evaluating"
):

    batch_end = min(
        batch_start + BATCH_SIZE,
        total_predictions
    )

    batch_items = [
        sample_dataset[i]
        for i in range(batch_start, batch_end)
    ]

    batch_size_actual = len(batch_items)

    # Store information for each question
    batch_results = []

    for item in batch_items:

        batch_results.append({
            "question": item["problem"],
            "actual_answer": normalize_answer(
                item["answer"]
            ),
            "actual_solution": item["solution"],

            "is_correct": False,
            "attempts_used": 0,

            "attempt_answers": [],
            "attempt_solutions": [],
        })


    # ========================================================
    # ATTEMPTS
    # ========================================================

    for attempt in range(1, MAX_ATTEMPTS + 1):

        # ----------------------------------------------------
        # Only generate for questions that aren't solved yet
        # ----------------------------------------------------

        active_indices = [
            i
            for i, result in enumerate(batch_results)
            if not result["is_correct"]
        ]

        if not active_indices:
            break

        active_items = [
            batch_items[i]
            for i in active_indices
        ]

        # ----------------------------------------------------
        # Generate
        # ----------------------------------------------------

        generated_texts = generate_batch(
            active_items
        )

        # ----------------------------------------------------
        # Process generations
        # ----------------------------------------------------

        for local_idx, generated_text in enumerate(
            generated_texts
        ):

            result_idx = active_indices[local_idx]

            result = batch_results[result_idx]

            result["attempts_used"] = attempt

            answer = extract_model_answer(
                generated_text
            )

            result["attempt_answers"].append(
                str(answer)
            )

            result["attempt_solutions"].append(
                generated_text
            )

            # Count generated tokens
            total_generation_tokens += len(
                tokenizer.encode(
                    generated_text,
                    add_special_tokens=False
                )
            )

            # ------------------------------------------------
            # Check answer
            # ------------------------------------------------

            if answer == result["actual_answer"]:

                result["is_correct"] = True

                if attempt == 1:
                    correct_pass1 += 1

                correct_pass2 += 1

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    for local_idx, result in enumerate(batch_results):

        question_number = (
            batch_start + local_idx + 1
        )

        if not result["is_correct"]:

            if (
                len(result["attempt_answers"]) > 0
                and result["attempt_answers"][-1] == "None"
            ):
                failed_extractions += 1

        # Last attempt's solution/answer
        if result["attempt_solutions"]:
            last_solution = result["attempt_solutions"][-1]
        else:
            last_solution = ""

        if result["attempt_answers"]:

            last_answer_raw = result["attempt_answers"][-1]

            last_answer = (
                None
                if last_answer_raw == "None"
                else last_answer_raw
            )

        else:
            last_answer = None

        verdict = (
            f"CORRECT "
            f"(Attempt {result['attempts_used']})"
            if result["is_correct"]
            else "INCORRECT"
        )

        print(
            f"[{question_number}/{total_predictions}] "
            f"Real: {result['actual_answer']} | "
            f"Final: {last_answer} | "
            f"Tries: {result['attempt_answers']} | "
            f"{verdict}"
        )

        writer.writerow({
            "question_number": question_number,
            "question": result["question"],
            "actual_answer": result["actual_answer"],
            "actual_solution": result["actual_solution"],
            "our_answer": (
                last_answer
                if last_answer is not None
                else "N/A"
            ),
            "our_solution": last_solution,
            "correct_or_not": result["is_correct"],
            "attempts_used": result["attempts_used"],
            "all_attempts_answers": " | ".join(
                result["attempt_answers"]
            ),
        })

    csv_file.flush()


csv_file.close()

elapsed_time = time.time() - start_time

pass1_acc = (
    correct_pass1 / total_predictions * 100
)

pass2_acc = (
    correct_pass2 / total_predictions * 100
)

questions_per_second = (
    total_predictions / elapsed_time
    if elapsed_time > 0
    else 0
)

print()
print("=" * 60)
print("BASE MODEL EVALUATION SUMMARY")
print("=" * 60)

print(
    f"Model                    : "
    f"{model_id}"
)

print(
    f"Total Evaluated          : "
    f"{total_predictions}"
)

print(
    f"First-Attempt (Pass@1)   : "
    f"{correct_pass1} "
    f"({pass1_acc:.2f}%)"
)

print(
    f"Any-of-2 (Pass@2)        : "
    f"{correct_pass2} "
    f"({pass2_acc:.2f}%)"
)

print(
    f"Failed Extractions       : "
    f"{failed_extractions}"
)

print(
    f"Total Time               : "
    f"{elapsed_time / 60:.2f} minutes"
)

print(
    f"Questions / Second       : "
    f"{questions_per_second:.4f}"
)

print(
    f"Generated Tokens         : "
    f"{total_generation_tokens:,}"
)

if elapsed_time > 0:

    print(
        f"Generated Tokens / Sec  : "
        f"{total_generation_tokens / elapsed_time:.2f}"
    )

print(
    f"Saved Results            : "
    f"{CSV_FILENAME}"
)

print("=" * 60)