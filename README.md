# GRPO-Research-Repo

Research repository for training and evaluating mathematical reasoning language models with **Group Relative Policy Optimization (GRPO)**, featuring a multi-signal reward suite (symbolic equivalence, chunked semantic similarity against reference reasoning traces, structural format checks, and anti-looping guards) and fast **vLLM** evaluation on **MATH-500**.

---

## Repository Structure

```text
GRPO-Research-Repo/
├── grpo_train.py                              # GRPO training script (TRL + LoRA + colocated vLLM)
├── math500_fast_eval.py                       # Fast vLLM evaluation on HuggingFaceH4/MATH-500
├── reward_function_testing/
│   └── test_reward_functions.py               # Standalone manual tester for reward functions
├── eval_csv/                                  # MATH-500 evaluation CSVs across 3 seeds
│   ├── seed-42/
│   ├── seed-46/
│   └── seed 102/
├── logs/                                      # JSONL reward & training logs (1000-step runs)
│   ├── rewards_log_base_without_cosine_1000steps.jsonl
│   ├── rewards_log_mathbert_1000steps.jsonl
│   ├── rewards_berta_log_1000steps.jsonl
│   └── rewards_log_Bert-MLM.jsonl
└── Evals-Compare.xlsx                         # Spreadsheet comparing evaluation runs
```

---

## Training (`grpo_train.py`)

`grpo_train.py` fine-tunes a 1B SFT math model using `trl.GRPOTrainer` with LoRA and colocated vLLM rollout generation.

### Model & Dataset
- **Base Model:** `AryanK123/Llama-3.2-1B-Instruct_SFT_Math-220kv00.04`
- **Target Hub Repo:** `AryanK123/Llama-3.2-1B-GRPO-DeepMath-06`
- **Dataset:** `zwhe99/DeepMath-103K` (`7,000` samples stratified across `topic` × rounded `difficulty`). For each problem, the shortest valid `r1_solution_{1,2,3}` trace with `<= 4096` tokens is selected as `baseline_trace`.
- **Prompt Format:** System prompt instructs the model to reason inside `<think>...</think>` tags and place the final answer inside `\boxed{}`.

### Reward Functions
All 7 reward functions in `grpo_train.py` are combined via `reward_weights=[3.0, 2.0, 2.0, 2.0, 1.5, 1.5, 1.0]`:

| Reward Function | Weight | Range | Purpose |
|---|---:|---:|---|
| `sympy_exact_match_reward` | `3.0` | `[-1.0, +1.0]` | Checks `\boxed{}` answer correctness via exact string match and `sympy.parsing.latex` equivalence (1s timeout). |
| `semantic_similarity_reward` | `2.0` | `[-1.0, +1.0]` | Splits `<think>` and `baseline_trace` into `N = 8` proportional chunks, encodes with `tbs17/MathBERT` (mean-pooled), computes mean cosine similarity, and gates smoothly by answer correctness (`sim` if correct, `sim - 1.0` if wrong). |
| `reasoning_completeness` | `2.0` | `[-1.0, +1.0]` | Verifies `<think>`, `</think>`, and `\boxed{}` after `</think>`. |
| `answer_consistency_reward` | `2.0` | `[-1.0, +0.5]` | Checks that the last `\boxed{}` inside `<think>` matches the last `\boxed{}` after `</think>`. |
| `step_by_step_accuracy` | `1.5` | `[-1.0, +1.0]` | Rewards transition words (`therefore`, `thus`, `hence`, etc.) and `=` equations inside `<think>`. |
| `think_tag_start_reward` | `1.5` | `[-1.0, +1.0]` | Enforces that the completion starts with `<think>`. |
| `loop_penalty` | `1.0` | `[-1.0, 0.0]` | Penalizes repeated lines (`< 50%` unique) or 15-word n-grams repeated `4+` times inside `<think>`. |

### Key Hyperparameters
- **LoRA:** `r=8`, `lora_alpha=16`, `target_modules=["q_proj", "v_proj", "k_proj", "o_proj"]`, `lora_dropout=0.05` (or resumes from `RESUME_FROM_CHECKPOINT` / `HUB_CHECKPOINT_SUBFOLDER`).
- **GRPOConfig:** `learning_rate=2e-5`, `optim="paged_adamw_8bit"`, `lr_scheduler_type="cosine"`, `warmup_steps=20`, `per_device_train_batch_size=4`, `gradient_accumulation_steps=2`, `num_generations=8`, `max_completion_length=4096`, `bf16=True`, `gradient_checkpointing=True`.
- **vLLM:** `use_vllm=True`, `vllm_mode="colocate"`, `vllm_gpu_memory_utilization=0.6`, `vllm_max_model_length=4096`.
- **Logging:** Configurable `LOGGING_BACKEND` (`"tensorboard"` or `"wandb"`) plus `RewardDumpCallback`, which appends step-level reward metrics to `REWARD_LOG_PATH` (`./reward_log.jsonl`).

---

## Evaluation (`math500_fast_eval.py`)

`math500_fast_eval.py` evaluates either the base SFT model (`USE_ADAPTER = False`) or the base model merged with a GRPO LoRA adapter (`USE_ADAPTER = True`) on `HuggingFaceH4/MATH-500` (500 test problems) using vLLM.

- **Generation:** `MAX_NEW_TOKENS = 4096`, `MAX_ATTEMPTS = 2` (`Pass@1` and `Pass@2`), `TEMPERATURE = 0.7`, `TOP_P = 0.9`, `CHUNK_SIZE = 100`.
- **Answer Matching:** Brace-matched `\boxed{...}` / `\fbox{...}` extraction, MATH-style LaTeX normalization, numeric comparison, and optional `math-verify` symbolic equivalence fallback.
- **Outputs:** Prints overall `Pass@1` / `Pass@2` accuracy, difficulty-level (`Level 1`–`Level 5`) and subject breakdowns, and saves per-problem predictions to CSV.

---

## MATH-500 Benchmark Results

Results computed from the evaluation CSVs in [`eval_csv/`](eval_csv/) (`n = 500` problems per run, `Pass@1` and `Pass@2` across seeds `42`, `46`, and `102`):

| Variant | Seed 42 (P@1 / P@2) | Seed 46 (P@1 / P@2) | Seed 102 (P@1 / P@2) | 3-Seed Mean (P@1 / P@2) |
|---|---:|---:|---:|---:|
| **Base (SFT)** | 23.60% / 34.20% | 26.80% / 36.80% | 28.40% / 37.40% | **26.27% / 36.13%** |
| **GRPO (No Cosine)** | 28.00% / 38.40% | 24.80% / 34.80% | 23.80% / 32.40% | **25.53% / 35.20%** |
| **GRPO (MathBERT)** | 25.20% / 37.60% | 25.60% / 34.20% | 22.40% / 35.20% | **24.40% / 35.67%** |
| **GRPO (Berta)** | 28.20% / 38.40% | 24.80% / 36.00% | 27.00% / 38.60% | **26.67% / 37.67%** |
| **GRPO (Bert-MLM)** | 28.40% / 37.60% | 26.20% / 36.60% | 26.40% / 37.80% | **27.00% / 37.33%** |

---

## Getting Started

### 1. Install Dependencies

For training (`grpo_train.py`):
```bash
pip install torch transformers datasets peft trl sentence-transformers sympy pandas numpy huggingface_hub bitsandbytes vllm
```

For evaluation (`math500_fast_eval.py`):
```bash
pip install vllm peft datasets transformers math-verify
```

### 2. Run GRPO Training
Edit the configuration constants at the top of [`grpo_train.py`](grpo_train.py) (`MODEL_ID`, `HUB_TARGET_REPO`, `RESUME_FROM_CHECKPOINT`, `LOGGING_BACKEND`), then run:
```bash
python grpo_train.py
```

### 3. Run MATH-500 Evaluation
Edit `base_model_id`, `adapter_id`, `USE_ADAPTER`, and `SEED` in [`math500_fast_eval.py`](math500_fast_eval.py), then run:
```bash
python math500_fast_eval.py
```

### 4. Test Reward Functions Locally
To manually inspect reward scores on custom completions without launching training:
```bash
python reward_function_testing/test_reward_functions.py
```
