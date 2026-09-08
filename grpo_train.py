import os
import re
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, PeftModel
from trl import GRPOConfig, GRPOTrainer

MODEL_ID = "AryanK123/Llama-3.2-1B-Instruct_SFT_Math-220kv00.04"
HUB_TARGET_REPO = "AryanK123/Llama-3.2-1B-GRPO-DeepMath"
DATASET_ID = "zwhe99/DeepMath-103K"
TOTAL_SAMPLES = 7000

# ── Checkpoint resumption ─────────────────────────────────────────────────────
# Set RESUME_FROM_CHECKPOINT to the Hub repo ID you're pushing to:
#   RESUME_FROM_CHECKPOINT = "AryanK123/Llama-3.2-1B-GRPO-DeepMath"
# OR a local checkpoint folder:
#   RESUME_FROM_CHECKPOINT = "./llama-3.2-1b-grpo-deepmath/last-checkpoint"
# Set to None to start a fresh training run.
RESUME_FROM_CHECKPOINT = None

# When loading from a Hub repo, the adapter is stored inside a subfolder
# (because hub_strategy="checkpoint" pushes to subfolders, not the repo root).
# Set this to the subfolder name on the Hub — usually "last-checkpoint".
# Has no effect when RESUME_FROM_CHECKPOINT is None or a local path.
HUB_CHECKPOINT_SUBFOLDER = "last-checkpoint"
# ─────────────────────────────────────────────────────────────────────────────

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


print("Loading raw dataset...")
raw_dataset = load_dataset(DATASET_ID, split="train")

metadata_df = pd.DataFrame({
    "idx": np.arange(len(raw_dataset)),
    "strata": np.round(raw_dataset["difficulty"]).astype(int)
})

BUFFER_SAMPLES = int(TOTAL_SAMPLES * 1.22)
total_available = len(metadata_df)
strata_counts = metadata_df["strata"].value_counts()

sampled_indices = []
for strata_val, count in strata_counts.items():
    subset = metadata_df[metadata_df["strata"] == strata_val]
    n_alloc = max(1, int(round((count / total_available) * BUFFER_SAMPLES)))
    sampled_indices.extend(subset.sample(n=min(n_alloc, len(subset)), random_state=42)["idx"].tolist())

sampled_dataset = raw_dataset.select(sampled_indices)

def process_and_select_trace(example):
    """
    Evaluates r1_solution_1, 2, 3 and selects the trace with the 
    minimum token count that is strictly <= 4096 tokens.
    """
    candidate_solutions = [
        example.get("r1_solution_1"),
        example.get("r1_solution_2"),
        example.get("r1_solution_3"),
    ]
    
    valid_traces = []
    for sol in candidate_solutions:
        if sol and isinstance(sol, str) and sol.strip():
            if len(sol) > 25000:
                continue
            token_count = len(tokenizer(sol, truncation=False, add_special_tokens=False)["input_ids"])
            if token_count <= 4096:
                valid_traces.append((sol, token_count))
    
    if not valid_traces:
        return {"has_valid_trace": False, "selected_trace": None}
    
    best_trace, _ = min(valid_traces, key=lambda x: x[1])
    return {"has_valid_trace": True, "selected_trace": best_trace}

# Map and filter ONLY the sampled slice (~8.5k rows)
processed_sample = sampled_dataset.map(process_and_select_trace, num_proc=4)
valid_sample = processed_sample.filter(lambda x: x["has_valid_trace"], num_proc=4)

# Trim to exact target count
final_sample = valid_sample.select(range(min(TOTAL_SAMPLES, len(valid_sample))))

def format_prompt(example):
    messages = [
        {
            "role": "system",
            "content": (
                "You are a mathematical reasoning assistant. First, think through your steps "
                "carefully between <think> and </think> tags. Then, provide your final response "
                "and enclose the final answer inside \\boxed{}."
            )
        },
        {"role": "user", "content": example["question"]}
    ]
    return {
        "prompt": tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True),
        "target_answer": str(example["final_answer"]).strip(),
        "baseline_trace": str(example["selected_trace"]).strip(),
        "difficulty": float(example["difficulty"])
    }

grpo_dataset = final_sample.map(
    format_prompt,
    remove_columns=final_sample.column_names,
    num_proc=4
)
print(f"Dataset prepared with {len(grpo_dataset)} samples for GRPO.")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map={"": 0}
)

# ── Load adapter or define fresh LoRA config ──────────────────────────────────
_resume_path = None   # local path used by both PeftModel and trainer.train()

if RESUME_FROM_CHECKPOINT is not None:
    _is_hub = not os.path.exists(RESUME_FROM_CHECKPOINT)

    if _is_hub:
        # trainer.train(resume_from_checkpoint=...) only accepts LOCAL paths.
        # Download the checkpoint subfolder from the Hub into the HF cache first.
        from huggingface_hub import snapshot_download
        print(f"Downloading checkpoint from Hub: "
              f"{RESUME_FROM_CHECKPOINT!r}  subfolder={HUB_CHECKPOINT_SUBFOLDER!r}")
        _cache_dir = snapshot_download(
            repo_id=RESUME_FROM_CHECKPOINT,
            allow_patterns=[f"{HUB_CHECKPOINT_SUBFOLDER}/**"],
        )
        _resume_path = os.path.join(_cache_dir, HUB_CHECKPOINT_SUBFOLDER)
    else:
        # Already a local path — use as-is
        _resume_path = RESUME_FROM_CHECKPOINT

    print(f"Loading adapter from local path: {_resume_path!r}")
    # Wrap the base model with the previously saved LoRA adapter.
    # PeftModel.from_pretrained merges the adapter weights without creating
    # a second LoRA layer, so we pass peft_config=None to GRPOTrainer below.
    model = PeftModel.from_pretrained(
        model,
        _resume_path,
        is_trainable=True,   # keeps adapter params in training mode
    )
    model.print_trainable_parameters()
    peft_config = None       # trainer must NOT wrap the model again
else:
    peft_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
# ─────────────────────────────────────────────────────────────────────────────

import re
import signal
from sympy import simplify
from sympy.parsing.latex import parse_latex
from sympy.parsing.latex.errors import LaTeXParsingError

class TimeoutException(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutException("SymPy parsing timed out.")

def check_sympy_equivalence(model_expr: str, target_expr: str, timeout: int = 1) -> bool:
    """Evaluates mathematical equivalence of two LaTeX strings with a timeout."""
    # Set the signal alarm for the timeout
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(timeout)
    
    try:
        # Convert LaTeX strings to SymPy objects
        sym_model = parse_latex(model_expr)
        sym_target = parse_latex(target_expr)
        
        # Simplify the difference. If mathematically equivalent, difference is 0.
        difference = simplify(sym_model - sym_target)
        is_equivalent = (difference == 0)
        
        signal.alarm(0) # Disable alarm on success
        return is_equivalent
    except (TimeoutException, LaTeXParsingError, Exception):
        # Catch timeouts, bad LaTeX syntax, and SymPy calculation errors
        signal.alarm(0)
        return False

def extract_numeric_tokens(text: str) -> list:
    """
    Extracts all numeric and LaTeX-numeric tokens from a string.
    Captures:
      - \frac{a}{b}  — LaTeX fractions
      - \sqrt{a}     — square roots
      - \sqrt[n]{a}  — nth roots
      - integers and decimals (including negatives)
    Returns a deduplicated list of raw token strings.
    """
    patterns = [
        r'\\frac\{[^}]*\}\{[^}]*\}',  # \frac{a}{b}
        r'\\sqrt(?:\[\d+\])?\{[^}]*\}',  # \sqrt{a} or \sqrt[n]{a}
        r'-?\d+\.?\d*(?:/\d+)?',          # integers, decimals, simple ratios
    ]
    tokens = []
    for pat in patterns:
        tokens.extend(re.findall(pat, text))
    # Deduplicate while preserving order
    seen = set()
    unique = []
    for t in tokens:
        if t not in seen:
            seen.add(t)
            unique.append(t)
    return unique

def intermediate_value_overlap_reward(completions, baseline_trace, **kwargs):
    """
    Reward: Intermediate Numeric Alignment with Baseline Trace.

    Extracts all numeric and LaTeX-numeric tokens from both the model's completion
    and the reference DeepSeek-R1 baseline trace. Uses check_sympy_equivalence to
    verify mathematical equivalence (not just string match) for each baseline token.

    If the sympy-verified overlap between the two token sets is > 50%  →  reward 2.0
    Otherwise                                                           →  reward 0.0

    This rewards the model for arriving at the same intermediate mathematical values
    as the reference solution, even if the wording and notation differ.
    """
    rewards = []
    for comp, trace in zip(completions, baseline_trace):
        trace_tokens = extract_numeric_tokens(str(trace))
        comp_tokens  = extract_numeric_tokens(comp)

        if not trace_tokens:
            # No numeric content in baseline — skip gracefully
            rewards.append(0.0)
            continue

        matched = 0
        for bt in trace_tokens:
            # Check if any completion token is sympy-equivalent to this baseline token
            for ct in comp_tokens:
                if bt == ct or check_sympy_equivalence(bt, ct, timeout=1):
                    matched += 1
                    break  # Count each baseline token at most once

        overlap_ratio = matched / len(trace_tokens)
        rewards.append(2.0 if overlap_ratio > 0.5 else 0.0)
    return rewards

def sympy_exact_match_reward(completions, target_answer, **kwargs):
    """
    Reward Function: Final Answer Equivalence
    Grades the extracted \boxed{} content using symbolic equivalence, 
    falling back to exact string match if symbolic parsing fails.
    """
    rewards = []
    for comp, target in zip(completions, target_answer):
        # 1. Extract Model Answer
        matches = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", comp)
        model_extracted = matches[-1].strip() if matches else ""
        
        # 2. Extract Target Answer
        target_clean = str(target).strip()
        target_matches = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", target_clean)
        if target_matches:
            target_clean = target_matches[-1].strip()
            
        # 3. Base Case: No answer extracted
        if not model_extracted:
            rewards.append(0.0)
            continue
            
        # 4. Fast Path: Exact string match
        if model_extracted == target_clean:
            rewards.append(1.0)
            continue
            
        # 5. Robust Path: SymPy Equivalence Check
        if check_sympy_equivalence(model_extracted, target_clean, timeout=1):
            rewards.append(1.0)
        else:
            rewards.append(0.0)
            
    return rewards

def step_by_step_accuracy(completions, **kwargs):
    """
    Reward 2: Mitigates sparse rewards.
    Checks for sequential reasoning markers and intermediate equations.
    Searches the full completion string — not just inside <think> tags —
    so that a model skipping the think block is still evaluated.
    """
    rewards = []
    transitions = ["therefore", "thus", "hence", "so", "since", "because", "implies", "let", "assume"]
    for comp in completions:
        text = comp.lower()
        has_transitions = any(word in text for word in transitions)
        eq_count = text.count("=")
        
        if has_transitions and eq_count >= 3:
            rewards.append(1.0)
        elif has_transitions or eq_count >= 1:
            rewards.append(0.5)
        else:
            rewards.append(0.0)
    return rewards


def reasoning_completeness(completions, **kwargs):
    """
    Reward 3: Enforces rigorous case coverage and prevents premature termination.
    Checks for sufficient length and logical conclusion markers at the tail end.
    Searches the full completion string — not just inside <think> tags —
    so that a model skipping the think block is still evaluated.
    """
    rewards = []
    conclusion_markers = ["finally", "conclude", "in conclusion", "solution is", "answer is", "so", "we get"]
    for comp in completions:
        text = comp.strip()
        if len(text) < 200:
            rewards.append(0.0)  # Too short for a real problem
            continue
            
        tail = text[-200:].lower()
        if any(marker in tail for marker in conclusion_markers):
            rewards.append(1.0)
        else:
            rewards.append(0.5)
    return rewards


def numeric_reasoning_depth(completions, **kwargs):
    """
    Reward 4: Prioritizes deep deduction.
    Measures the density of mathematical operators to penalize text fluff.
    Searches the full completion string — not just inside <think> tags —
    so that a model skipping the think block is still evaluated.
    """
    rewards = []
    math_ops = {'+', '-', '*', '/', '^', '\\sqrt', '\\frac', '_{', '^{'}
    for comp in completions:
        op_count = sum(comp.count(op) for op in math_ops)
        
        if op_count > 30:
            rewards.append(1.0)
        elif op_count > 10:
            rewards.append(0.5)
        else:
            rewards.append(0.0)
    return rewards


def structural_format_penalty(completions, **kwargs):
    """
    Penalty 5: Harsh structural gatekeeper (replaces format_compliance_strict + no_thinking_penalty).

    Applies a -3.0 penalty if ANY of the three required structural elements are absent or mis-ordered:
      1. The completion must START with <think>   (opening tag must lead the response)
      2. The completion must contain </think>     (thinking block must be closed)
      3. \\boxed{} must appear AFTER </think>     (boxed answer must follow the reasoning block)

    Rewards +0.5 when all three conditions are correctly met, to provide a positive signal.

    This is intentionally harsh: a model that skips any one of these elements, or places the
    boxed answer before the closing think tag, receives a strong negative signal regardless
    of whatever other reward it earned.
    """
    rewards = []
    for comp in completions:
        stripped = comp.strip()
        has_open_tag  = stripped.startswith("<think>")
        has_close_tag = "</think>" in stripped

        # \boxed{} must exist AND appear strictly after the </think> closing tag
        close_tag_pos = stripped.find("</think>")
        boxed_pos     = stripped.find("\\boxed{")
        has_boxed_after_think = (boxed_pos != -1) and (close_tag_pos != -1) and (boxed_pos > close_tag_pos)

        if has_open_tag and has_close_tag and has_boxed_after_think:
            rewards.append(2)   # positive signal for correct structure
        else:
            rewards.append(-3.0)  # harsh penalty for any structural violation
    return rewards

def answer_in_thinking_penalty(completions, **kwargs):
    """
    Penalizes the model if it outputs the final \boxed{} answer inside the <think> tags.
    This forces the model to conclude its reasoning before committing to an answer.
    """
    rewards = []
    for comp in completions:
        think_match = re.search(r"<think>(.*?)</think>", comp, re.DOTALL)
        if think_match and "\\boxed{" in think_match.group(1):
            rewards.append(-1.0)
        else:
            rewards.append(0.0)
    return rewards

def extreme_length_penalty(completions, **kwargs):
    """
    Penalizes excessively long completions to mitigate reward hacking 
    where the model loops redundant text to trigger step/depth bonuses.
    """
    rewards = []
    for comp in completions:
        # 3500 characters acts as a heuristic threshold for a 1B model's attention span
        if len(comp) > 3500:
            rewards.append(-0.5)
        else:
            rewards.append(0.0)
    return rewards

def baseline_trace_length_penalty(completions, baseline_trace, **kwargs):
    """
    Penalizes completions that are longer than the corresponding baseline DeepSeek-R1 trace.
    This discourages the model from generating unnecessarily verbose or rambling outputs
    when a more concise reasoning path (the reference trace) already exists.

    Applies -1.0 if len(completion) > len(baseline_trace), else 0.0.
    """
    rewards = []
    for comp, trace in zip(completions, baseline_trace):
        if len(comp) > len(str(trace)):
            rewards.append(-1.0)
        else:
            rewards.append(0.0)
    return rewards

def unclosed_think_penalty(completions, **kwargs):
    """
    Penalizes the model heavily if it opens a <think> tag but fails to close it.
    This trains the policy to manage its token budget and actually arrive at a conclusion.
    """
    rewards = []
    for comp in completions:
        # If it starts thinking but never stops, penalize it
        if "<think>" in comp and "</think>" not in comp:
            rewards.append(-2.0)
        else:
            rewards.append(0.0)
    return rewards

def loop_penalty(completions, **kwargs):
    """
    Penalizes models that get stuck in a reasoning loop.
    Detects loops by checking for excessive repetition of 15-word sequences
    or high duplication of lines across the full completion string.
    Searches the full completion — not just inside <think> tags — so that
    a model skipping the think block is still evaluated for repetition.
    """
    rewards = []
    for comp in completions:
        text = comp.strip().lower()

        # 1. Line-based repetition check
        # Only check non-empty lines that are long enough to be meaningful
        lines = [line.strip() for line in text.split('\n') if len(line.strip()) > 10]
        line_repetition_ratio = 1.0
        if len(lines) > 10:
            unique_lines = set(lines)
            line_repetition_ratio = len(unique_lines) / len(lines)

        # 2. N-gram based repetition check (15-word chunks)
        words = text.split()
        n = 15
        max_repetition_count = 0

        if len(words) >= n:
            # Create a list of all 15-word sequences
            ngrams = [" ".join(words[i:i+n]) for i in range(len(words)-n+1)]

            # Count frequencies
            ngram_counts = {}
            for ng in ngrams:
                ngram_counts[ng] = ngram_counts.get(ng, 0) + 1

            max_repetition_count = max(ngram_counts.values())

        # Apply penalties based on thresholds
        # Trigger 1: A 15-word sequence is repeated 4 or more times
        # Trigger 2: Less than 50% of the lines are unique
        if max_repetition_count > 3 or (len(lines) > 10 and line_repetition_ratio < 0.5):
            rewards.append(-1.5)
        else:
            rewards.append(0.0)

    return rewards

training_args = GRPOConfig(
    output_dir="./llama-3.2-1b-grpo-deepmath",
    learning_rate=2e-5,
    optim="paged_adamw_8bit",
    lr_scheduler_type="cosine",
    warmup_steps=5,
    logging_steps=5,

    per_device_train_batch_size=4,
    gradient_accumulation_steps=2,
    num_generations=4,
    max_completion_length=2048,
    
    use_vllm=False,
    #hata diya aryan
    fp16=False,
    bf16= True,
    gradient_checkpointing=True,

    save_strategy="steps",
    save_steps=25,
    save_total_limit=3,
    push_to_hub=True,
    hub_model_id=HUB_TARGET_REPO,
    hub_strategy="checkpoint",
    report_to="none",
    
    # Weights match the reward_funcs order below (11 functions).
    # [sympy_exact, step_by_step, reasoning_completeness, numeric_depth,
    #  structural_format, answer_in_thinking, extreme_length,
    #  baseline_trace_length, unclosed_think, loop_penalty,
    #  intermediate_value_overlap]
    reward_weights=[3.0, 0.8, 0.5, 1.0, 2.5, 1.5, 0.3, 1.5, 2.0, 1.5, 1.5]
)

trainer = GRPOTrainer(
    model=model,
    peft_config=peft_config,
    # Reward functions in the order matching reward_weights above
    reward_funcs=[
        sympy_exact_match_reward,
        step_by_step_accuracy,
        reasoning_completeness,
        numeric_reasoning_depth,
        structural_format_penalty,
        answer_in_thinking_penalty,
        extreme_length_penalty,
        baseline_trace_length_penalty,
        unclosed_think_penalty,
        loop_penalty,
        intermediate_value_overlap_reward,
    ],
    args=training_args,
    train_dataset=grpo_dataset,
)


trainer.train(resume_from_checkpoint=_resume_path)
trainer.save_model("./final-checkpoint")
trainer.push_to_hub(commit_message="Training complete - Final GRPO Model")
tokenizer.push_to_hub(HUB_TARGET_REPO)
 
 