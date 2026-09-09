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
    Checks for sequential reasoning markers and intermediate equations INSIDE
    the <think> block only.

    Scoping to <think> prevents the model from hacking this reward by placing
    transition words / equations anywhere in the completion (e.g. after </think>).
    Requires at least 2 distinct transition words (not just 1) to earn the full reward.

    Reward +1.0 : >= 2 transitions AND >= 3 equations inside <think>
    Reward +0.5 : 1 transition OR >= 1 equation inside <think>
    Reward  0.0 : no reasoning signals found, OR no <think> block present
    """
    rewards = []
    transitions = ["therefore", "thus", "hence", "since", "because", "implies", "assume", "suppose", "observe"]
    for comp in completions:
        think_match = re.search(r"<think>(.*?)</think>", comp, re.DOTALL)
        if not think_match:
            rewards.append(-1)
            continue

        text = think_match.group(1).lower()
        # Count distinct transition words that are present (not just any occurrence of 1 word)
        transition_count = sum(1 for word in transitions if word in text)
        eq_count = text.count("=")

        if transition_count >= 2 and eq_count >= 3:
            rewards.append(1.0)
        elif transition_count >= 1 or eq_count >= 1:
            rewards.append(0.5)
        else:
            rewards.append(0.0)
    return rewards


def reasoning_completeness(completions, **kwargs):
    """
    Reward 3: Enforces rigorous case coverage and prevents premature termination.
    Checks that the TAIL of the <think> block contains a conclusion marker.

    Scoping to the tail of <think> (not the full completion) prevents the model
    from hacking this by appending boilerplate like "so we get the answer" after
    </think> as filler text.

    The think content must also be >= 200 non-whitespace chars to prevent trivially
    short blocks from earning the reward.

    Reward +1.0 : think block is substantial AND tail has a conclusion marker
    Reward +0.5 : think block is substantial but tail has no conclusion marker
    Reward  0.0 : no <think> block, or think content < 200 non-ws chars
    """
    rewards = []
    conclusion_markers = ["finally", "conclude", "in conclusion", "solution is", "answer is", "we get", "therefore"]
    for comp in completions:
        think_match = re.search(r"<think>(.*?)</think>", comp, re.DOTALL)
        if not think_match:
            rewards.append(-1)
            continue

        inner = think_match.group(1)
        # Require substantial non-whitespace content in think block
        non_ws = len(re.sub(r"\s+", "", inner))
        if non_ws < 200:
            rewards.append(0.0)
            continue

        tail = inner.strip()[-200:].lower()
        if any(marker in tail for marker in conclusion_markers):
            rewards.append(1.0)
        else:
            rewards.append(0.5)
    return rewards


def numeric_reasoning_depth(completions, **kwargs):
    """
    Reward 4: Prioritizes deep deduction.
    Measures the density of unambiguous mathematical operators INSIDE <think> only.

    Scoping to <think> prevents the model from hacking this by injecting math
    symbols outside the reasoning block (e.g. in the boxed answer area).

    Note: bare '-' is intentionally excluded because it fires on English hyphens
    and em-dashes in regular prose (e.g. "step-by-step").

    Reward +1.0 : > 30 math operator occurrences inside <think>
    Reward +0.5 : > 10 math operator occurrences inside <think>
    Reward  0.0 : <= 10 operators, or no <think> block present
    """
    rewards = []
    # '-' deliberately excluded: too common in English prose (hyphens, dashes)
    math_ops = {'+', '*', '/', '^', '\\sqrt', '\\frac', '_{', '^{'}
    for comp in completions:
        think_match = re.search(r"<think>(.*?)</think>", comp, re.DOTALL)
        if not think_match:
            rewards.append(-1)
            continue

        inner = think_match.group(1)
        op_count = sum(inner.count(op) for op in math_ops)

        if op_count > 30:
            rewards.append(1.0)
        elif op_count > 10:
            rewards.append(0.5)
        else:
            rewards.append(0.0)
    return rewards


def think_tag_start_reward(completions, **kwargs):
    """
    Format Check 1: Does the completion START with a <think> token?

    The model must open its response with a <think> tag before any other text.
    This is the most basic structural requirement — without it, the rest of the
    format is meaningless.

    Reward  +1.0 : completion starts with <think>
    Penalty -2.0 : completion does not start with <think>
    """
    rewards = []
    for comp in completions:
        stripped = comp.strip()
        if stripped.startswith("<think>"):
            rewards.append(1.0)
        else:
            rewards.append(-2.0)
    return rewards


def think_content_length_reward(completions, **kwargs):
    """
    Format Check 2: Is there enough content between <think> and </think>?

    Extracts the text between the FIRST <think> and the FIRST </think> tags
    and checks its length after stripping whitespace. This prevents the model
    from hacking the reward by stuffing spaces/newlines to inflate the count.

    Reward   0.0 : think-block content has >= 100 non-whitespace characters (acceptable reasoning)
    Penalty -2.0 : think-block content has  < 100 non-whitespace characters (trivially short / empty)

    If no think block is found at all, applies the -2.0 penalty.
    """
    rewards = []
    for comp in completions:
        match = re.search(r"<think>(.*?)</think>", comp, re.DOTALL)
        if match:
            # Strip ALL whitespace before counting to prevent padding hacks
            content = match.group(1).strip()
            non_ws_chars = len(re.sub(r"\s+", "", content))
            if non_ws_chars >= 100:
                rewards.append(0.0)
            else:
                rewards.append(-2.0)
        else:
            # No think block found — penalise
            rewards.append(-2.0)
    return rewards


def boxed_outside_think_reward(completions, **kwargs):
    """
    Format Check 3: Is the \boxed{} answer OUTSIDE (after) the </think> tags?

    Finds the position of the LAST </think> tag and checks whether \boxed{}
    appears strictly after it. Using the LAST </think> guards against the
    multiple-tag hack where a model places extra closing tags before the answer.

    Reward  +2.0 : \boxed{} exists and appears after the final </think>
    Penalty -1.0 : \boxed{} is missing, or does not appear after the final </think>
    """
    rewards = []
    for comp in completions:
        # Use rfind to get the position of the LAST </think> tag
        last_close_tag_pos = comp.rfind("</think>")
        boxed_pos = comp.find("\\boxed{")

        if (boxed_pos != -1) and (last_close_tag_pos != -1) and (boxed_pos > last_close_tag_pos):
            rewards.append(2.0)
        else:
            rewards.append(-1.0)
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
    
    # Weights match the reward_funcs order below (12 functions).
    # [sympy_exact, step_by_step, reasoning_completeness, numeric_depth,
    #  think_tag_start, think_content_length, boxed_outside_think,
    #  answer_in_thinking, baseline_trace_length, unclosed_think,
    #  loop_penalty, intermediate_value_overlap]
    reward_weights=[2.0, 0.8, 0.5, 1.0, 2.0, 1.5, 2.0, 1.5, 1.5, 2.0, 1.5, 1.5]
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
        think_tag_start_reward,          # Format Check 1: must start with <think>
        think_content_length_reward,     # Format Check 2: think block >= 100 non-ws chars
        boxed_outside_think_reward,      # Format Check 3: \boxed{} must be after </think>
        answer_in_thinking_penalty,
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
 
 