import os
import re
import json
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TrainerCallback
from peft import LoraConfig, PeftModel
from trl import GRPOConfig, GRPOTrainer
from sentence_transformers import SentenceTransformer

MODEL_ID = "AryanK123/Llama-3.2-1B-Instruct_SFT_Math-220kv00.04"
HUB_TARGET_REPO = "AryanK123/Llama-3.2-1B-GRPO-DeepMath-06"
DATASET_ID = "zwhe99/DeepMath-103K"
TOTAL_SAMPLES = 7000

# ── Logging backend ────────────────────────────────────────────────────────
# "tensorboard" needs no API key/internet and works fine on Kaggle.
# Switch to "wandb" if you'd rather have a hosted live dashboard —
# just set LOGGING_BACKEND = "wandb" and make sure WANDB_API_KEY is set
# (e.g. via kaggle_secrets) before trainer.train() is called.
LOGGING_BACKEND = "tensorboard"
LOGGING_DIR = "./logs"
REWARD_LOG_PATH = "./reward_log.jsonl"

# ── Encoder model for semantic similarity reward ──────────────────────────────
# Loaded once globally to avoid re-loading on every reward call.
_similarity_encoder = SentenceTransformer("all-MiniLM-L6-v2")
_similarity_encoder.max_seq_length = 512
_similarity_encoder.eval()

# ── Checkpoint resumption ─────────────────────────────────────────────────────
# Set RESUME_FROM_CHECKPOINT to the Hub repo ID you're pushing to:
#   RESUME_FROM_CHECKPOINT = "AryanK123/Llama-3.2-1B-GRPO-DeepMath"
# OR a local checkpoint folder:
#   RESUME_FROM_CHECKPOINT = "./llama-3.2-1b-grpo-deepmath/last-checkpoint"
# Set to None to start a fresh training rue
RESUME_FROM_CHECKPOINT = "AryanK123/Llama-3.2-1B-GRPO-DeepMath-06"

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
    "topic": raw_dataset["topic"],
    "difficulty_bucket": np.round(raw_dataset["difficulty"]).astype(int)
})
metadata_df["strata"] = (
    metadata_df["topic"].astype(str) + "_" + metadata_df["difficulty_bucket"].astype(str)
)

BUFFER_SAMPLES = int(TOTAL_SAMPLES * 1.22)
total_available = len(metadata_df)
strata_counts = metadata_df["strata"].value_counts()

print(f"Stratifying over {len(strata_counts)} (topic x difficulty) cells "
      f"across {metadata_df['topic'].nunique()} topics.")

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

# bnb_config = BitsAndBytesConfig(
#     load_in_4bit=True,
#     bnb_4bit_quant_type="nf4",
#     bnb_4bit_compute_dtype=torch.bfloat16,
#     bnb_4bit_use_double_quant=True,
# )

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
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
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(timeout)
    try:
        sym_model  = parse_latex(model_expr)
        sym_target = parse_latex(target_expr)
        difference = simplify(sym_model - sym_target)
        is_equivalent = (difference == 0)
        signal.alarm(0)
        return is_equivalent
    except (TimeoutException, LaTeXParsingError, Exception):
        signal.alarm(0)
        return False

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

    Reward   1.0 : think-block content has >= 300 non-whitespace characters (acceptable reasoning)
    Penalty -2.0 : think-block content has  < 300 non-whitespace characters (trivially short / empty)

    If no think block is found at all, applies the -2.0 penalty.
    """
    rewards = []
    for comp in completions:
        match = re.search(r"<think>(.*?)</think>", comp, re.DOTALL)
        if match:
            # Strip ALL whitespace before counting to prevent padding hacks
            content = match.group(1).strip()
            non_ws_chars = len(re.sub(r"\s+", "", content))
            if non_ws_chars >= 300:
                rewards.append(1.0)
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


def clean_outside_think_reward(completions, **kwargs):
    """
    Format Check 4: Is the text OUTSIDE <think>...</think> clean?

    The ideal completion looks like:
        <think> ... all reasoning ... </think>\boxed{answer}

    NOTHING except the \boxed{} answer should appear outside the think block.
    Any extra prose ("Therefore...", "The answer is...", filler sentences, etc.)
    means the model is leaking reasoning outside the designated zone.

    Method:
      1. Find the LAST </think> tag (rfind — consistent with FC3 to close the
         find-vs-rfind exploit where a model inserts an early fake </think>
         with filler between two closing tags, keeping chars under 50)
      2. Collect: everything BEFORE <think> + everything AFTER the LAST </think>
      3. Strip all \boxed{...} occurrences (expected and allowed)
      4. Strip stray <think>/<think> tag strings (structural tokens, not content)
      5. Count remaining non-whitespace characters

    Reward  +1.0 : <= 50 non-ws chars outside after cleanup
                   (clean format — only the boxed answer lives outside think)
    Penalty -2.0 : >  50 non-ws chars outside after cleanup
                   (model is writing reasoning / filler outside think tags)
    Penalty -1.0 : no </think> tag found (structure too broken to evaluate)
    """
    rewards = []
    for comp in completions:
        think_start    = comp.find("<think>")
        # Use rfind (LAST </think>) — consistent with FC3, closes the
        # early-fake-tag exploit
        last_think_end = comp.rfind("</think>")

        if last_think_end == -1:
            # No closing tag — can't determine outside content
            rewards.append(-1.0)
            continue

        # Text before the FIRST <think> (should be empty ideally)
        before_think = comp[:think_start] if think_start != -1 else ""
        # Text after the LAST </think>
        after_think  = comp[last_think_end + len("</think>"):]
        outside_text = before_think + after_think

        # Strip \boxed{...} — the boxed answer is expected and allowed
        outside_cleaned = re.sub(
            r'\\boxed\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}',
            "",
            outside_text
        )
        # Strip stray <think> / </think> tag strings — structural tokens,
        # not reasoning content; must not count toward the char limit
        outside_cleaned = re.sub(r'</?think>', "", outside_cleaned)

        remaining_non_ws = len(re.sub(r"\s+", "", outside_cleaned))

        if remaining_non_ws <= 50:
            rewards.append(1.0)
        else:
            rewards.append(-2.0)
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
    Penalizes completions whose <think> block is longer than the reference
    DeepSeek-R1 baseline trace. Scoped to think-block content only so that
    text outside <think> (e.g. the \boxed{} line) does not inflate the count.

    Penalty -1.0 : think-block length > baseline trace length
    Reward   0.0 : think-block length <= baseline trace length
    Penalty -1.0 : no complete <think>...</think> block found
    """
    rewards = []
    for comp, trace in zip(completions, baseline_trace):
        think_match = re.search(r"<think>(.*?)</think>", comp, re.DOTALL)
        if not think_match:
            rewards.append(-1.0)
            continue

        think_content = think_match.group(1)
        if len(think_content) > len(str(trace)):
            rewards.append(-1.0)
        else:
            rewards.append(0.0)
    return rewards

def unclosed_think_penalty(completions, **kwargs):
    """
    Penalizes the model if it opens a <think> tag but fails to close it.
    This trains the policy to manage its token budget and arrive at a conclusion.

    Scoped to think-tag structure only — no full-text search.

    Penalty -2.0 : <think> exists but </think> is missing (unclosed block)
    Penalty -1.0 : no <think> tag at all (no reasoning block started)
    Reward   0.0 : complete <think>...</think> block found
    """
    rewards = []
    for comp in completions:
        has_open  = "<think>"  in comp
        has_close = "</think>" in comp

        if has_open and not has_close:
            rewards.append(-2.0)  # opened but never closed
        elif not has_open:
            rewards.append(-1.0)  # no think block at all
        else:
            rewards.append(0.0)   # properly closed
    return rewards

def loop_penalty(completions, **kwargs):
    """
    Penalizes models that get stuck in a reasoning loop INSIDE the <think> block.
    Scoped to think-block content only — the model should not be penalised for
    repeating its \boxed{} answer, section headers, or any text outside think.

    Returns -1.0 if no complete <think>...</think> block is found.

    Detects loops via two signals:
      1. Line repetition: < 50% unique lines among lines longer than 10 chars
      2. N-gram repetition: any 15-word sequence repeats 4+ times
    """
    rewards = []
    for comp in completions:
        think_match = re.search(r"<think>(.*?)</think>", comp, re.DOTALL)
        if not think_match:
            rewards.append(-1.0)
            continue

        text = think_match.group(1).strip().lower()

        # 1. Line-based repetition check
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
            ngrams = [" ".join(words[i:i+n]) for i in range(len(words)-n+1)]
            ngram_counts = {}
            for ng in ngrams:
                ngram_counts[ng] = ngram_counts.get(ng, 0) + 1
            max_repetition_count = max(ngram_counts.values())

        # Trigger 1: A 15-word sequence is repeated 4+ times
        # Trigger 2: Less than 50% of lines are unique
        if max_repetition_count > 3 or (len(lines) > 10 and line_repetition_ratio < 0.5):
            rewards.append(-1.5)
        else:
            rewards.append(0.0)

    return rewards


def _chunk_text(text: str, num_chunks: int = 3) -> list:
    """Splits text into num_chunks roughly equal proportional segments (head, middle, tail)."""
    text = text.strip()
    if not text:
        return [""] * num_chunks
    n = len(text)
    chunk_size = max(1, n // num_chunks)
    chunks = []
    for i in range(num_chunks):
        start = i * chunk_size
        end = (i + 1) * chunk_size if i < num_chunks - 1 else n
        chunks.append(text[start:end].strip())
    return chunks


def semantic_similarity_reward(completions, baseline_trace, target_answer, **kwargs):
    """
    Reward: Chunked Semantic Similarity between completion reasoning and baseline trace.

    Splits both the completion's <think> block and the DeepSeek-R1 baseline trace into 
    3 proportional segments (head / setup, middle / manipulation, tail / conclusion),
    encodes each corresponding chunk pair with all-MiniLM-L6-v2 (max_seq_length=512),
    and computes the average cosine similarity across all blocks.

    Reward assignment:
      - If \\boxed{} answer is CORRECT: reward =  if (avg_similarity > 0.5) give reward +sim  else -(1-sim)
      - If \\boxed{} answer is WRONG:   reward = -1.0
      - If no <think> block present:   reward = -1.0
    """
    rewards = []
    num_chunks = 4

    # ── Collect all corresponding chunk pairs across samples ──────────────
    all_think_chunks = []
    all_trace_chunks = []
    sample_indices = []

    for i, (comp, trace) in enumerate(zip(completions, baseline_trace)):
        think_match = re.search(r"<think>(.*?)</think>", comp, re.DOTALL)
        if think_match:
            t_chunks = _chunk_text(think_match.group(1), num_chunks=num_chunks)
            b_chunks = _chunk_text(str(trace), num_chunks=num_chunks)
            all_think_chunks.extend(t_chunks)
            all_trace_chunks.extend(b_chunks)
            sample_indices.append(i)

    # ── Batch encode all chunks in a single pass ──────────────────────────
    avg_similarities = {}
    if all_think_chunks:
        with torch.no_grad():
            think_emb = _similarity_encoder.encode(
                all_think_chunks, convert_to_tensor=True, show_progress_bar=False
            )
            trace_emb = _similarity_encoder.encode(
                all_trace_chunks, convert_to_tensor=True, show_progress_bar=False
            )
            chunk_sims = torch.nn.functional.cosine_similarity(think_emb, trace_emb, dim=1)

        # Reshape to [num_valid_samples, num_chunks] and calculate mean per sample
        chunk_sims = chunk_sims.view(-1, num_chunks)
        mean_sims = chunk_sims.mean(dim=1).tolist()

        for idx, mean_sim in zip(sample_indices, mean_sims):
            avg_similarities[idx] = mean_sim

    # ── Assign rewards with answer-correctness gating ────────────────────
    for i, (comp, target) in enumerate(zip(completions, target_answer)):
        if i not in avg_similarities:
            rewards.append(-1.0)
            continue

        sim = max(0.0, avg_similarities[i])  

        # Extract model answer from \boxed{}
        matches = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", comp)
        model_extracted = matches[-1].strip() if matches else ""

        # Extract target answer (strip \boxed{} wrapper if present)
        target_clean = str(target).strip()
        target_matches = re.findall(
            r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", target_clean
        )
        if target_matches:
            target_clean = target_matches[-1].strip()

        # Check correctness: exact string match → sympy equivalence fallback
        is_correct = False
        if model_extracted:
            if model_extracted == target_clean:
                is_correct = True
            else:
                is_correct = check_sympy_equivalence(
                    model_extracted, target_clean, timeout=1
                )

        if is_correct:
            if(sim >= 0.5):
                rewards.append(sim)
            else:
                rewards.append(-(1-sim))
        else:
            rewards.append(-1.0)

    return rewards


# ── Equation extraction helpers ───────────────────────────────────────────────

# Matches LaTeX equations of the form  LHS = RHS  where neither side is empty.
# Covers bare math, \frac, \sqrt, \sum, \int etc. by capturing everything up to
# the next newline / end-of-block, then splitting on the FIRST '='.
# We deliberately exclude inequality operators (≠ ≤ ≥ < >) to only grade strict
# equality statements that SymPy can verify via simplify(LHS - RHS) == 0.
_EQ_PATTERN = re.compile(
    r"(?<![<>!])=(?![=>])",   # a bare '=' that is NOT part of !=, ==, <=, >=
)

def _extract_equations(text: str) -> list[str]:
    """
    Extract candidate 'LHS = RHS' equations from a block of LaTeX/mixed text.

    Strategy:
      1. Split on newlines to get individual lines.
      2. For each line, find the FIRST bare '=' (ignoring !=, ==, <=, >=).
      3. Treat everything before that '=' as LHS and everything after as RHS.
      4. Return (lhs, rhs) string pairs where both sides are non-empty after stripping.
    """
    equations = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        # Find position of first bare '='
        match = _EQ_PATTERN.search(line)
        if match is None:
            continue
        lhs = line[:match.start()].strip()
        rhs = line[match.end():].strip()
        # Discard degenerate or empty sides
        if lhs and rhs:
            equations.append((lhs, rhs))
    return equations


def _is_equation_valid(lhs: str, rhs: str, timeout: int = 1) -> bool:
    """
    Return True if SymPy confirms  simplify(parse_latex(lhs) - parse_latex(rhs)) == 0.
    Uses the same SIGALRM-based timeout guard as check_sympy_equivalence.
    """
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(timeout)
    try:
        sym_lhs = parse_latex(lhs)
        sym_rhs = parse_latex(rhs)
        result = simplify(sym_lhs - sym_rhs) == 0
        signal.alarm(0)
        return bool(result)
    except (TimeoutException, LaTeXParsingError, Exception):
        signal.alarm(0)
        return False


def _equations_are_equivalent(lhs1: str, rhs1: str, lhs2: str, rhs2: str, timeout: int = 1) -> bool:
    """
    Return True if two equations are symbolically the same, i.e.
      parse_latex(lhs1) - parse_latex(rhs1)  ≡  parse_latex(lhs2) - parse_latex(rhs2)
    This lets us match  'x = 2'  in the completion against  '2 = x'  in the trace.
    """
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(timeout)
    try:
        diff1 = parse_latex(lhs1) - parse_latex(rhs1)
        diff2 = parse_latex(lhs2) - parse_latex(rhs2)
        result = simplify(diff1 - diff2) == 0
        signal.alarm(0)
        return bool(result)
    except (TimeoutException, LaTeXParsingError, Exception):
        signal.alarm(0)
        return False


def equation_correctness_reward(completions, **kwargs):
    """
    Reward: Equation Validity Check.

    For each completion:
      1. Extract all 'LHS = RHS' equations from inside the <think> block.
      2. For each equation, verify mathematical correctness via SymPy
         (simplify(LHS - RHS) == 0, with a 1-second timeout per equation).
      3. Compute validity_ratio = n_valid / n_total.

    Counts per sample:
      n_total        : total equations extracted from <think>
      n_valid        : equations that pass SymPy validation

    Penalty -1.0 : no <think>...</think> block found, OR no equations extracted

    Reward formula — TODO: set values with user.
    """
    rewards = []

    for comp in completions:
        # ── 1. Extract think block ────────────────────────────────────────
        think_match = re.search(r"<think>(.*?)</think>", comp, re.DOTALL)
        if not think_match:
            rewards.append(-1.0)
            continue

        think_text = think_match.group(1)

        # ── 2. Extract equations from the think block ─────────────────────
        comp_equations = _extract_equations(think_text)
        if not comp_equations:
            rewards.append(-1.0)
            continue

        # ── 3. Validate each equation via SymPy ───────────────────────────
        n_total = len(comp_equations)
        n_valid = 0

        for lhs, rhs in comp_equations:
            if _is_equation_valid(lhs, rhs, timeout=1):
                n_valid += 1

        validity_ratio = n_valid / n_total  # in [0.0, 1.0]

        # ── 4. Assign reward ──────────────────────────────────────────────
        # +2.0 : all equations valid   (validity_ratio == 1.0)
        # +1.0 : majority valid        (0.7 <= validity_ratio < 1.0)
        # -1.0 : too many wrong        (validity_ratio < 0.7)
        if validity_ratio == 1.0:
            rewards.append(2.0)
        elif validity_ratio >= 0.7:
            rewards.append(1.0)
        else:
            rewards.append(-1.0)

    return rewards


# ── Reward logging callback ────────────────────────────────────────────────
# TRL's GRPOTrainer already computes rewards/{func_name}/mean and
# rewards/{func_name}/std for every function in reward_funcs, plus
# `reward`, `reward_std`, and completions/mean_length — but only if those
# get routed to report_to. This callback additionally dumps every logged
# metric (whatever backend is active) to a local JSONL file each
# logging_steps interval, so you have a durable, backend-independent record
# even if the Kaggle session drops or wandb disconnects mid-run.
class RewardDumpCallback(TrainerCallback):
    def __init__(self, path=REWARD_LOG_PATH):
        self.path = path

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and any(k.startswith("rewards/") or k == "reward" for k in logs):
            record = {"step": state.global_step, **logs}
            with open(self.path, "a") as f:
                f.write(json.dumps(record) + "\n")


training_args = GRPOConfig(
    output_dir="./llama-3.2-1b-grpo-deepmath",

    learning_rate=2e-5,
    optim="paged_adamw_8bit",
    lr_scheduler_type="cosine",
    warmup_steps=20,
    logging_steps=5,

    per_device_train_batch_size=4,
    gradient_accumulation_steps=2,
    num_generations=4,

    max_completion_length=2048,

    # ───────────── vLLM ─────────────
    use_vllm=True,
    vllm_mode="colocate",
    vllm_gpu_memory_utilization=0.5,
    vllm_max_model_length=4096,
    # ─────────────────────────────────

    fp16=False,
    bf16=True,
    gradient_checkpointing=True,

    save_strategy="steps",
    save_steps=25,
    save_total_limit=3,

    push_to_hub=True,
    hub_model_id=HUB_TARGET_REPO,
    hub_strategy="checkpoint",

    # ───────────── Reward / completion logging ─────────────
    # This is the key change: report_to must point at a real backend for
    # TRL to emit rewards/{func_name}/mean|std, reward, reward_std, and
    # completions/mean_length at all. "none" (the original setting)
    # silently drops all of it.
    report_to=LOGGING_BACKEND,
    log_completions=True,      # periodically logs sample completions + their reward breakdown
    num_completions_to_print=4,
    # ──────────────────────────────────────────────────────

    reward_weights=[
        2.5, 0.8, 0.5, 1.0,
        2.0, 1.5, 2.0, 2.0,
        1.5, 1.5, 2.0, 1.5, 2.5, 1.5
    ]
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
        clean_outside_think_reward,      # Format Check 4: nothing but \boxed{} outside think
        answer_in_thinking_penalty,
        baseline_trace_length_penalty,
        unclosed_think_penalty,
        loop_penalty,
        semantic_similarity_reward,     # Semantic similarity gated on correctness
        equation_correctness_reward,     # Equation validity: +2 all correct, +1 >=70%, -1 <70%
    ],
    args=training_args,
    train_dataset=grpo_dataset,
)

trainer.add_callback(RewardDumpCallback())

trainer.train(resume_from_checkpoint=_resume_path)
trainer.save_model("./final-checkpoint")
trainer.push_to_hub(commit_message="Training complete - Final GRPO Model")
tokenizer.push_to_hub(HUB_TARGET_REPO)

# ── After training: quick way to reload and plot the JSONL reward log ──────
# import pandas as pd
# df = pd.DataFrame([json.loads(l) for l in open(REWARD_LOG_PATH)])
# reward_cols = [c for c in df.columns if c.startswith("rewards/") and c.endswith("/mean")]
# df.plot(x="step", y=["reward"] + reward_cols, subplots=True, figsize=(10, 3*len(reward_cols)))