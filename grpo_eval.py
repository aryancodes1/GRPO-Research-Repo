import csv
import re
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# Model repositories
base_model_id = "AryanK123/Llama-3.2-1B-Instruct_SFT_Math-220kv00.04"
adapter_id = "AryanK123/Llama-3.2-1B-GRPO-DeepMath"

# 1. Load the tokenizer
tokenizer = AutoTokenizer.from_pretrained(base_model_id)

# 2. Configure 4-bit quantization to match the training environment
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

# 3. Load the base SFT model
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    quantization_config=bnb_config,
    device_map="auto",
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
csv_filename = "gsm8k_evaluation_results.csv"
fieldnames = [
    "question_number",
    "question",
    "actual_answer",
    "actual_solution",
    "our_answer",
    "our_solution",
    "correct_or_not"
]

csv_file = open(csv_filename, mode="w", newline="", encoding="utf-8")
writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
writer.writeheader()

# 8. Evaluation Loop
correct_predictions = 0
total_predictions = len(sample_dataset)
failed_extractions = 0

print(f"Starting evaluation on {total_predictions} questions...\n")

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
            )
        },
        {"role": "user", "content": question}
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=2096,
            temperature=0.1,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    our_solution = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    our_answer = extract_model_answer(our_solution)

    # Verdict Check
    if our_answer is None:
        verdict = "FAILED_EXTRACTION"
        is_correct = False
        failed_extractions += 1
    elif our_answer == actual_answer:
        verdict = "CORRECT"
        is_correct = True
        correct_predictions += 1
    else:
        verdict = "INCORRECT"
        is_correct = False

    # Console Log
    print(f"[{idx}/{total_predictions}] Real: {actual_answer} | Ours: {our_answer} | Verdict: {verdict}")

    # Write Row to CSV Immediately
    writer.writerow({
        "question_number": idx,
        "question": question,
        "actual_answer": actual_answer,
        "actual_solution": actual_solution,
        "our_answer": our_answer if our_answer is not None else "N/A",
        "our_solution": our_solution,
        "correct_or_not": is_correct
    })
    csv_file.flush()

csv_file.close()

# 9. Final Metrics Summary
accuracy = (correct_predictions / total_predictions) * 100
print("\n" + "=" * 50)
print("EVALUATION SUMMARY")
print("=" * 50)
print(f"Total Evaluated     : {total_predictions}")
print(f"Correct Predictions : {correct_predictions}")
print(f"Failed Extractions  : {failed_extractions}")
print(f"Overall Accuracy    : {accuracy:.2f}%")
print(f"Saved Results to    : {csv_filename}")
print("=" * 50)