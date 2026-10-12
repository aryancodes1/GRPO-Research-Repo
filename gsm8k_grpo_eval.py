import csv
import re
import time
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from tqdm import tqdm


# ============================================================
# 1. CONFIGURATION
# ============================================================

base_model_id = "AryanK123/Llama-3.2-1B-Instruct_SFT_Math-220kv00.04"
adapter_id = "AryanK123/Llama-3.2-1B-GRPO-DeepMath-04"

CSV_FILENAME = "gsm8k_grpo_evaluation_results.csv"

MAX_NEW_TOKENS = 2048

MAX_ATTEMPTS = 3

BATCH_SIZE = 4

TEMPERATURE = 0.7

SEED = 42

SAMPLE_SIZE = 100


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

tokenizer = AutoTokenizer.from_pretrained(base_model_id)

# Required for batching
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Left padding is preferable for causal LM generation
tokenizer.padding_side = "left"


# ============================================================
# 4. LOAD MODEL + ADAPTER
# ============================================================

print("Loading base model...")

# 2. Configure 4-bit NF4 quantization (commented out — uncomment to enable)
# bnb_config = BitsAndBytesConfig(
#     load_in_4bit=True,
#     bnb_4bit_quant_type="nf4",
#     bnb_4bit_compute_dtype=torch.bfloat16,
#     bnb_4bit_use_double_quant=True,
# )

base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    attn_implementation="sdpa",
    # quantization_config=bnb_config,  # uncomment to enable 4-bit QLoRA
)

print("Applying GRPO LoRA adapter...")

model = PeftModel.from_pretrained(base_model, adapter_id)
model.eval()

# Enable KV cache
model.config.use_cache = True

print("GRPO model loaded.")
print()


# ============================================================
# 5. LOAD GSM8K
# ============================================================

print("Loading GSM8K...")

dataset = load_dataset(
    "openai/gsm8k",
    "main",
    split="test"
)

print(f"Original dataset size: {len(dataset)}")


# ============================================================
# 6. ANSWER PARSING & NORMALIZATION
# ============================================================

def parse_gsm8k_solution(full_answer):
    """
    GSM8K ground-truth answers are formatted as:
        <step-by-step solution> #### <final numeric answer>
    Returns (solution_text, answer_str).
    """
    if "#### " in full_answer:
        parts = full_answer.split("#### ")
        solution = parts[0].strip()
        # Remove commas so "1,000" == "1000"
        answer = parts[-1].replace(",", "").strip()
        return solution, answer
    return full_answer.strip(), None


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
        # Normalize: strip and remove commas
        return matches[-1].strip().replace(",", "")

    return None


def safe_int(value):
    """Try to convert value to int. Returns None if not possible."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def answers_match(model_answer, ground_truth):
    """
    Compare answers as integers where possible;
    fall back to string equality otherwise.
    """
    if model_answer is None or ground_truth is None:
        return False
    model_int = safe_int(model_answer)
    truth_int = safe_int(ground_truth)
    if model_int is not None and truth_int is not None:
        return model_int == truth_int
    # Fallback: string comparison
    return model_answer == ground_truth


# ============================================================
# 8. SAMPLE DATA
# ============================================================

sample_size = min(SAMPLE_SIZE, len(dataset))

sample_dataset = (
    dataset
    .shuffle(seed=SEED)
    .select(range(sample_size))
)

print(f"Evaluating {len(sample_dataset)} questions (seed={SEED}).")
print()


# ============================================================
# 9. SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = (
    "You are a mathematical reasoning assistant. First, think through your steps "
    "carefully between <think> and </think> tags. Then, provide your final response "
    "and enclose the final answer inside \\boxed{}."
)


# ============================================================
# 10. CSV SETUP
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
# 11. METRICS
# ============================================================

correct_pass1 = 0
correct_pass_at_3 = 0

total_predictions = len(sample_dataset)

failed_extractions = 0

total_generation_tokens = 0

start_time = time.time()


# ============================================================
# 12. GENERATION FUNCTION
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
                "content": item["question"],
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
# 13. EVALUATION LOOP
# ============================================================

print("=" * 60)
print("STARTING EVALUATION")
print(f"Model (base)   : {base_model_id}")
print(f"Adapter        : {adapter_id}")
print(f"Dataset        : GSM8K (seed={SEED})")
print(f"Questions      : {total_predictions}")
print(f"Batch size     : {BATCH_SIZE}")
print(f"Max attempts   : {MAX_ATTEMPTS}")
print(f"Max new tokens : {MAX_NEW_TOKENS}")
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

        actual_solution, actual_answer = parse_gsm8k_solution(
            item["answer"]
        )

        batch_results.append({
            "question": item["question"],
            "actual_answer": actual_answer,
            "actual_solution": actual_solution,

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
            # Check answer (compare as integers)
            # ------------------------------------------------

            if answers_match(answer, result["actual_answer"]):

                result["is_correct"] = True

                if attempt == 1:
                    correct_pass1 += 1

                correct_pass_at_3 += 1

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

pass3_acc = (
    correct_pass_at_3 / total_predictions * 100
)

questions_per_second = (
    total_predictions / elapsed_time
    if elapsed_time > 0
    else 0
)

print()
print("=" * 60)
print("GRPO MODEL EVALUATION SUMMARY (GSM8K)")
print("=" * 60)

print(
    f"Model (base)             : "
    f"{base_model_id}"
)

print(
    f"Adapter                  : "
    f"{adapter_id}"
)

print(
    f"Dataset                  : "
    f"GSM8K (seed={SEED}, n={SAMPLE_SIZE})"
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
    f"Any-of-3 (Pass@3)        : "
    f"{correct_pass_at_3} "
    f"({pass3_acc:.2f}%)"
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
        f"Generated Tokens / Sec   : "
        f"{total_generation_tokens / elapsed_time:.2f}"
    )

print(
    f"Saved Results            : "
    f"{CSV_FILENAME}"
)

print("=" * 60)
