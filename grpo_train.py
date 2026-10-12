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
from sentence_transformers import SentenceTransformer, models as st_models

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
# MathBERT (tbs17/MathBERT) is a BERT model pretrained on mathematical corpora
# (max tokenizer limit = 512 tokens).  Because it is not a native sentence-
# transformers checkpoint we build it manually with mean-pooling, which is the
# standard approach for adapting any HuggingFace transformer for sentence
# embeddings.
_MATHBERT_MODEL = "tbs17/MathBERT"
_word_embedding_model = st_models.Transformer(_MATHBERT_MODEL)
_pooling_model = st_models.Pooling(
    _word_embedding_model.get_word_embedding_dimension(),
    pooling_mode_mean_tokens=True,
)
_similarity_encoder = SentenceTransformer(modules=[_word_embedding_model, _pooling_model])
_similarity_encoder.eval()

# Number of chunks per sample, derived from model token limits:
#   LLM max output  = 4096 tokens
#   Encoder max seq = _similarity_encoder.max_seq_length  (512 for MathBERT)
#   => chunks needed = 4096 // 512 = 8  (adapts automatically on model swap)
_LLM_MAX_TOKENS = 4096
_NUM_SIM_CHUNKS = max(1, _LLM_MAX_TOKENS // _similarity_encoder.max_seq_length)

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

    Normalized to [-1, +1]:
      +1.0 : correct answer (exact or symbolic match)
      -0.5 : no \boxed{} answer found
      -1.0 : wrong answer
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

        # 3. Base Case: No answer extracted — mild penalty (tried but failed to commit)
        if not model_extracted:
            rewards.append(-0.5)
            continue

        # 4. Fast Path: Exact string match
        if model_extracted == target_clean:
            rewards.append(1.0)
            continue

        # 5. Robust Path: SymPy Equivalence Check
        if check_sympy_equivalence(model_extracted, target_clean, timeout=1):
            rewards.append(1.0)
        else:
            rewards.append(-1.0)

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
    Structural Format Completeness Check.

    Verifies that every completion has the full expected structure:
      <think> ... </think>\\boxed{answer}

    Three components are checked independently:
      1. Has a <think> opening tag
      2. Has a matching </think> closing tag (i.e. the block is properly closed)
      3. Has a \\boxed{} answer AFTER the last </think>

    Normalized to [-1, +1]:
      +1.0 : all three present — complete and correct format
       0.0 : <think>...</think> closed but no \\boxed{} after it
      -1.0 : <think> opened but never closed (truncated / runaway generation)
      -1.0 : no <think> tag at all
    """
    rewards = []
    for comp in completions:
        has_open  = "<think>"  in comp
        has_close = "</think>" in comp

        if not has_open or not has_close:
            # No think block at all, or opened but never closed
            rewards.append(-1.0)
            continue

        # Check that \boxed{} exists AFTER the last </think>
        last_close_pos = comp.rfind("</think>")
        after_think    = comp[last_close_pos + len("</think>"):]
        has_boxed      = "\\boxed{" in after_think

        if has_boxed:
            rewards.append(1.0)   # complete: closed think block + answer present
        else:
            rewards.append(0.0)   # closed think block but missing the answer

    return rewards

def think_tag_start_reward(completions, **kwargs):
    """
    Format Check 1: Does the completion START with a <think> token?

    The model must open its response with a <think> tag before any other text.
    This is the most basic structural requirement — without it, the rest of the
    format is meaningless.

    Normalized to [-1, +1]:
      +1.0 : completion starts with <think>
      -1.0 : completion does not start with <think>
    """
    rewards = []
    for comp in completions:
        stripped = comp.strip()
        if stripped.startswith("<think>"):
            rewards.append(1.0)
        else:
            rewards.append(-1.0)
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
            rewards.append(-1.0)
        else:
            rewards.append(0.0)

    return rewards


def _chunk_text_n(text: str, n: int) -> list:
    """Splits text into exactly n proportional segments."""
    text = text.strip()
    if not text:
        return [""] * n
    length = len(text)
    chunks = []
    for i in range(n):
        start = (i * length) // n
        end = ((i + 1) * length) // n
        chunks.append(text[start:end].strip())
    return chunks


def semantic_similarity_reward(completions, baseline_trace, target_answer, **kwargs):
    """
    Reward: Chunked Semantic Similarity between completion reasoning and baseline trace.

    The number of chunks N is fixed per encoder model:
        N = _LLM_MAX_TOKENS // _similarity_encoder.max_seq_length
          = 4096 // 512  = 8  (for MathBERT with max_seq_length=512)

    Both the completion <think> block and the baseline trace are split into
    exactly N proportional segments. Chunk sizes differ between the two texts
    (they have different lengths) but the count N is the same, keeping the
    positional pairing valid. Since each chunk is 1/N of a ~4096-token output,
    it comfortably fits within the encoder's token limit.

    Each chunk pair is encoded with MathBERT + mean-pooling and compared via
    cosine similarity; the mean across all N chunks is the sample-level score.

    Reward assignment:
      - If \\boxed{} answer is CORRECT: reward = sim in [0.0, +1.0]
      - If \\boxed{} answer is WRONG:   reward = mild negative scaled by similarity
      - If no <think> block present:   reward = -1.0
    """
    # ── Collect all corresponding chunk pairs across samples ──────────────
    # NUM_CHUNKS is fixed per encoder: _LLM_MAX_TOKENS // encoder.max_seq_length
    # Both texts are split into exactly _NUM_SIM_CHUNKS proportional segments,
    # so each chunk covers the same fraction of its source text and fits within
    # the encoder's token limit.
    # sample_meta: list of (sample_index, N) for later offset-based slicing.
    all_think_chunks = []
    all_trace_chunks = []
    sample_meta = []

    for i, (comp, trace) in enumerate(zip(completions, baseline_trace)):
        think_match = re.search(r"<think>(.*?)</think>", comp, re.DOTALL)
        if not think_match:
            continue   # missing <think> → caught by avg_similarities miss below

        think_text = think_match.group(1).strip()
        trace_text = str(trace).strip()

        if not think_text or not trace_text:
            continue

        t_chunks = _chunk_text_n(think_text, _NUM_SIM_CHUNKS)
        b_chunks = _chunk_text_n(trace_text, _NUM_SIM_CHUNKS)

        all_think_chunks.extend(t_chunks)
        all_trace_chunks.extend(b_chunks)
        sample_meta.append((i, _NUM_SIM_CHUNKS))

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

        # Recover per-sample means using variable chunk counts
        chunk_sims_list = chunk_sims.tolist()
        offset = 0
        for sample_idx, n_chunks in sample_meta:
            sample_sims = chunk_sims_list[offset: offset + n_chunks]
            avg_similarities[sample_idx] = sum(sample_sims) / len(sample_sims)
            offset += n_chunks

    rewards = []   # rebuilt in order by the assignment loop below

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

        # Smooth blend: avoid the hard cliff at sim=0.5.
        # Correct answers: reward scales linearly with similarity in [0, +1].
        # Wrong answers:   reward is a mild penalty scaled by how far the
        #                  reasoning was from the reference (less wrong → less penalty).
        # This gives the model a differentiable signal even when it's incorrect.
        if is_correct:
            rewards.append(float(sim))          # [0.0, +1.0]
        else:
            rewards.append(float(sim - 1.0))    # [-1.0, 0.0]

    return rewards


def answer_consistency_reward(completions, **kwargs):
    """
    Internal Consistency Check: Does the final answer inside <think> match
    the final answer outside </think>?

    A well-formed completion should look like:
      <think>
        ... reasoning ...
        \\boxed{X}   ← scratch/intermediate answer
      </think>
      \\boxed{X}    ← final committed answer (must match)

    Method:
      1. Split the completion into INSIDE (think block) and OUTSIDE text.
      2. Extract the LAST \\boxed{} from inside the think block.
      3. Extract the LAST \\boxed{} from outside (after the last </think>).
      4. Compare them: exact string match first, SymPy equivalence as fallback.

    Normalized to [-1, +1]:
      +1.0 : both present and consistent (inner answer == outer answer)
      -1.0 : both present but inconsistent (model changed its mind)
       0.0 : no \\boxed{} found inside <think> (model didn't commit inside)
      -0.5 : no \\boxed{} found outside </think> (no final answer)
      -1.0 : no <think>...</think> block at all
    """
    _BOXED_RE = re.compile(r"\\\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")

    rewards = []
    for comp in completions:
        # ── 1. Locate the think block ─────────────────────────────────────
        think_match = re.search(r"<think>(.*?)</think>", comp, re.DOTALL)
        if not think_match:
            rewards.append(-1.0)
            continue

        inside_text  = think_match.group(1)
        # Everything after the LAST </think>
        last_close   = comp.rfind("</think>")
        outside_text = comp[last_close + len("</think>"):]

        # ── 2. Extract last \boxed{} from each zone ───────────────────────
        inner_matches = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", inside_text)
        outer_matches = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", outside_text)

        inner_answer = inner_matches[-1].strip() if inner_matches else ""
        outer_answer = outer_matches[-1].strip() if outer_matches else ""

        # ── 3. Edge cases ─────────────────────────────────────────────────
        if not outer_answer:
            # No committed final answer outside think
            rewards.append(-0.5)
            continue

        if not inner_answer:
            # Model didn't write a boxed answer during reasoning — neutral
            rewards.append(0.0)
            continue

        # ── 4. Compare: exact match first, then SymPy equivalence ─────────
        if inner_answer == outer_answer:
            rewards.append(0.5)
        elif check_sympy_equivalence(inner_answer, outer_answer, timeout=1):
            rewards.append(0.5)
        else:
            rewards.append(-1.0)  # inconsistent: think says X, output says Y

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
    num_generations=8,

    max_completion_length=4096,

    # ───────────── vLLM ─────────────
    use_vllm=True,
    vllm_mode="colocate",
    vllm_gpu_memory_utilization=0.6,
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
    #log_completions=True,      # periodically logs sample completions + their reward breakdown
    #num_completions_to_print=4,
    # ──────────────────────────────────────────────────────

    # ── Reward weights (one per reward function, same order as reward_funcs) ──
    # All rewards are in [-1, +1]. Weights reflect priority:
    #   - sympy_exact_match_reward    : highest — ground truth correctness signal
    #   - semantic_similarity_reward  : second  — rewards correct reasoning path
    #   - reasoning_completeness      : high    — enforces <think>...</think>\boxed{} contract
    #   - answer_consistency_reward   : high    — inner boxed must match outer boxed
    #   - step_by_step_accuracy       : moderate — encourages structured reasoning
    #   - think_tag_start_reward      : moderate — enforces opening format
    #   - loop_penalty                : lower   — anti-degeneration guard
    reward_weights=[3.0, 2.0, 2.0, 2.0, 1.5, 1.5, 1.0]
)

trainer = GRPOTrainer(
    model=model,
    peft_config=peft_config,
    reward_funcs=[
        sympy_exact_match_reward,        # [-1, +1] Ground truth correctness
        semantic_similarity_reward,      # [-1, +1] Reasoning path quality (smooth gate)
        reasoning_completeness,          # [-1, +1] Structural: <think>...</think>\boxed{}
        answer_consistency_reward,       # [-1, +1] Inner \boxed{} == outer \boxed{}
        step_by_step_accuracy,           # [-1, +1] Structured reasoning markers
        think_tag_start_reward,          # [-1, +1] Format: must open with <think>
        loop_penalty,                    # [-1,  0] Anti-degeneration guard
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