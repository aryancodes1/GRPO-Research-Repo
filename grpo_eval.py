import csv
import re
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# Model repositories
base_model_id = "AryanK123/Llama-3.2-1B-Instruct_SFT_Math-220kv00.04"
adapter_id = "AryanK123/Llama-3.2-1B-GRPO-DeepMath-04"

# 1. Load the tokenizer
tokenizer = AutoTokenizer.from_pretrained(base_model_id)

# 2. Configure 4-bit NF4 quantization (commented out — uncomment to enable)
# bnb_config = BitsAndBytesConfig(
#     load_in_4bit=True,
#     bnb_4bit_quant_type="nf4",
#     bnb_4bit_compute_dtype=torch.bfloat16,
#     bnb_4bit_use_double_quant=True,
# )
# 3. Load the base SFT model in native bf16
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    # quantization_config=bnb_config,  # uncomment to enable 4-bit QLoRA
)

# 4. Apply the trained LoRA adapter
model = PeftModel.from_pretrained(base_model, adapter_id)
model.eval()

# 5. Load and Sample GSM8K Dataset
dataset = load_dataset("openai/gsm8k", "main", split="test")
sample_dataset = dataset.shuffle(seed=42).select(range(100))


# 6. Extraction Helper Functions
def extract_model_answer(text):
    matches = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    if matches:
        return matches[-1].strip()
    return None


def parse_gsm8k_solution(full_answer):
    if "#### " in full_answer:
        parts = full_answer.split("#### ")
        solution = parts[0].strip()
        answer = parts[-1].replace(",", "").strip()
        return solution, answer
    return full_answer.strip(), None


# 7. CSV File Setup
csv_filename = "gsm8k_grpo_evaluation_results.csv"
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

csv_file = open(csv_filename, mode="w", newline="", encoding="utf-8")
writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
writer.writeheader()

# 8. Evaluation Loop with Max 3 Attempts
correct_pass1 = 0
correct_pass_at_3 = 0
total_predictions = len(sample_dataset)
failed_extractions = 0
MAX_ATTEMPTS = 3

print(
    f"Starting GRPO model evaluation on {total_predictions} questions (max {MAX_ATTEMPTS} attempts per question)...\n"
)

for idx, item in enumerate(sample_dataset, start=1):
    question = item["question"]
    actual_solution, actual_answer = parse_gsm8k_solution(item["answer"])

    messages = [
        {
            "role": "system",
            "content": (
                "You are a mathematical reasoning assistant. First, think through your steps "
                "carefully between <think> and </think> tags. Then, provide your final response "
                "and enclose the final answer inside \\boxed{}."
            ),
        },
        {"role": "user", "content": question},
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    ).to(model.device)

    is_correct = False
    attempts_used = 0
    attempt_answers = []
    last_solution = ""
    last_answer = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        attempts_used = attempt

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=2048,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        last_solution = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )
        last_answer = extract_model_answer(last_solution)
        attempt_answers.append(str(last_answer))

        if last_answer == actual_answer:
            is_correct = True
            if attempt == 1:
                correct_pass1 += 1
            correct_pass_at_3 += 1
            break

    if last_answer is None and not is_correct:
        failed_extractions += 1

    verdict = f"CORRECT (Attempt {attempts_used})" if is_correct else "INCORRECT"
    print(
        f"[{idx}/{total_predictions}] Real: {actual_answer} | Final: {last_answer} | Tries: {attempt_answers} | Verdict: {verdict}"
    )

    writer.writerow(
        {
            "question_number": idx,
            "question": question,
            "actual_answer": actual_answer,
            "actual_solution": actual_solution,
            "our_answer": last_answer if last_answer is not None else "N/A",
            "our_solution": last_solution,
            "correct_or_not": is_correct,
            "attempts_used": attempts_used,
            "all_attempts_answers": " | ".join(attempt_answers),
        }
    )
    csv_file.flush()

csv_file.close()

# 9. Final Metrics Summary
pass1_acc = (correct_pass1 / total_predictions) * 100
pass3_acc = (correct_pass_at_3 / total_predictions) * 100

print("\n" + "=" * 50)
print("GRPO MODEL EVALUATION SUMMARY")
print("=" * 50)
print(f"Total Evaluated       : {total_predictions}")
print(f"First-Attempt (Pass@1): {correct_pass1} ({pass1_acc:.2f}%)")
print(f"Any-of-3 (Pass@3)     : {correct_pass_at_3} ({pass3_acc:.2f}%)")
print(f"Final Unresolved Fails: {failed_extractions}")
print(f"Saved Results to      : {csv_filename}")
print("=" * 50)
