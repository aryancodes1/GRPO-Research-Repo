# 🧠 GRPO Math Reasoning Fine-Tuning

Fine-tuning **Llama-3.2-1B-Instruct** with **Group Relative Policy Optimization (GRPO)** to produce structured, step-by-step mathematical reasoning — trained on the [DeepMath-103K](https://huggingface.co/datasets/zwhe99/DeepMath-103K) dataset.

> **Base Model:** [`AryanK123/Llama-3.2-1B-Instruct_SFT_Math-220kv00.04`](https://huggingface.co/AryanK123/Llama-3.2-1B-Instruct_SFT_Math-220kv00.04)  
> **GRPO Model (Hub):** [`AryanK123/Llama-3.2-1B-GRPO-DeepMath`](https://huggingface.co/AryanK123/Llama-3.2-1B-GRPO-DeepMath)

---

## 📌 Overview

This repo implements a GRPO reinforcement learning loop that teaches a 1B-parameter language model to:

1. **Think** — produce structured internal reasoning inside `<think>…</think>` tags
2. **Answer** — commit to a final answer enclosed in `\boxed{}` placed **after** `</think>`
3. **Self-regulate** — avoid pathological behaviors like looping, skipping reasoning, or leaking answers inside the think block
4. **Align with reference traces** — match the intermediate numeric values and conciseness of DeepSeek-R1 reference solutions

The training uses **11 custom reward functions** weighted to balance answer correctness, reasoning quality, format compliance, baseline-trace alignment, and anti-hacking penalties.

---

## 🗂️ Repository Structure

```
GRPO-Research-Repo/
├── grpo_train.py                       # Main training script (dataset prep + reward functions + GRPO loop)
├── grpo_eval.py                        # Evaluation script (GSM8K, 100-sample, outputs CSV)
├── reward_function_testing/
│   └── test_reward_functions.py        # Manual unit tests for all reward functions
└── .env                                # Environment variables (API keys, tokens)
```

---

## 🎯 Expected Output Format

The model is trained to produce completions in this exact format:

```
<think>
Let x = 2. Since x + y = 5, therefore y = 3.
Thus the product xy = 6.
</think>
The answer is \boxed{6}
```

Three structural conditions are enforced as non-negotiable:
1. The completion **must start with `<think>`**
2. The completion **must contain `</think>`**
3. `\boxed{}` **must appear after `</think>`** — not inside it

---

## ⚖️ Reward Functions

Eleven reward functions are applied simultaneously during GRPO training. Each completion receives a weighted sum of their outputs.

| # | Function | Weight | Range | Purpose |
|---|----------|--------|-------|---------|
| 1 | `sympy_exact_match_reward` | **3.0** | `{0, 1}` | Primary correctness signal — exact or symbolic `\boxed{}` match via SymPy |
| 2 | `step_by_step_accuracy` | **0.8** | `{0, 0.5, 1}` | Transition words (*therefore*, *since*, …) and `=` count across full completion |
| 3 | `reasoning_completeness` | **0.5** | `{0, 0.5, 1}` | ≥200-char completion with conclusion markers in the last 200 chars |
| 4 | `numeric_reasoning_depth` | **1.0** | `{0, 0.5, 1}` | Math operator density (`+, -, \frac, \sqrt, …`) across full completion |
| 5 | `structural_format_penalty` | **2.5** | `{-3, +2}` | Harsh gatekeeper — rewards correct structure, harshly penalizes any violation |
| 6 | `answer_in_thinking_penalty` | **1.5** | `{-1, 0}` | Penalizes `\boxed{}` leaking inside `<think>` |
| 7 | `extreme_length_penalty` | **0.3** | `{-0.5, 0}` | Penalizes completions >3500 chars (reward-hacking via padding) |
| 8 | `baseline_trace_length_penalty` | **1.5** | `{-1, 0}` | Penalizes completions longer than the reference R1 trace |
| 9 | `unclosed_think_penalty` | **2.0** | `{-2, 0}` | Heavy penalty for opening `<think>` but never closing it |
| 10 | `loop_penalty` | **1.5** | `{-1.5, 0}` | Detects repetitive n-gram loops and low line-uniqueness ratios |
| 11 | `intermediate_value_overlap_reward` | **1.5** | `{0, 2}` | SymPy-verified overlap of numeric tokens vs. baseline trace — >50% overlap → reward |

### Reward Logic at a Glance

```
sympy_exact_match_reward:
  +1.0  ← \boxed{answer} matches target (string or symbolic via SymPy)
   0.0  ← no \boxed{}, or wrong answer

step_by_step_accuracy:       [searches full completion, not just <think>]
  +1.0  ← has transition word AND ≥ 3 '=' signs
  +0.5  ← has transition word OR ≥ 1 '=' sign
   0.0  ← neither

reasoning_completeness:      [searches full completion, not just <think>]
  +1.0  ← completion ≥ 200 chars AND conclusion marker in last 200 chars
  +0.5  ← completion ≥ 200 chars but no conclusion marker
   0.0  ← too short

numeric_reasoning_depth:     [searches full completion, not just <think>]
  +1.0  ← > 30 math operators
  +0.5  ← > 10 math operators
   0.0  ← ≤ 10 operators

structural_format_penalty:
  +2.0  ← starts with <think>, contains </think>, AND \boxed{} appears after </think>
  -3.0  ← ANY of the three conditions above are violated

answer_in_thinking_penalty:
  -1.0  ← \boxed{} found inside <think>…</think>
   0.0  ← clean

extreme_length_penalty:
  -0.5  ← total completion > 3500 characters
   0.0  ← within limit

baseline_trace_length_penalty:
  -1.0  ← len(completion) > len(baseline_trace)
   0.0  ← more concise than or equal to the reference

unclosed_think_penalty:
  -2.0  ← <think> opened but </think> never appears
   0.0  ← properly closed or no <think>

loop_penalty:                [searches full completion, not just <think>]
  -1.5  ← a 15-word sequence repeats > 3 times, OR
           < 50% of lines are unique (when > 10 lines)
   0.0  ← no looping detected

intermediate_value_overlap_reward:
  +2.0  ← > 50% of baseline trace's numeric/LaTeX tokens are SymPy-equivalent
           to tokens in the completion
   0.0  ← ≤ 50% overlap, or no numeric content in baseline
```

### Design Principles

- **Functions 2, 3, 4, 10** search the **full completion string** — not just inside `<think>` tags. This ensures a model that skips the think block is still graded on its actual output, rather than silently receiving `0.0`.
- **`structural_format_penalty`** is bidirectional: it rewards correct format (`+2.0`) and harshly penalizes violations (`-3.0`), replacing the old `format_compliance_strict` and `no_thinking_penalty` pair.
- **`intermediate_value_overlap_reward`** uses `check_sympy_equivalence` for comparison, meaning `\frac{1}{2}`, `0.5`, and `1/2` are treated as identical.

---

## 🛠️ Setup

### Prerequisites

- Python ≥ 3.10
- CUDA GPU (4-bit quantized, single GPU training)
- A Hugging Face account with write access

### Install Dependencies

```bash
pip install torch transformers datasets peft trl bitsandbytes sympy pandas numpy tqdm rouge-score
```

### Environment Variables

Create a `.env` file (or export directly) with:

```env
HF_TOKEN=hf_your_huggingface_token_here
```

---

## 🚀 Usage

### 1. Training

```bash
python grpo_train.py
```

**What it does:**
- Stratified-samples 7,000 examples from DeepMath-103K by difficulty
- Filters to the shortest valid reference trace (≤ 4096 tokens) per problem
- Loads the base model in 4-bit NF4 with LoRA (`r=8`, `alpha=16`)
- Runs GRPO with all 11 reward functions
- Checkpoints every 25 steps → pushes to Hugging Face Hub

**Key hyperparameters:**

| Parameter | Value |
|-----------|-------|
| Learning rate | `2e-5` (cosine decay) |
| Optimizer | `paged_adamw_8bit` |
| Batch size | `4` (grad accum = 2) |
| Generations per prompt | `4` |
| Max completion tokens | `2048` |
| Warmup steps | `5` |
| Precision | `bf16` |

### 2. Evaluation

```bash
python grpo_eval.py
```

**What it does:**
- Loads the base model in 4-bit quantization
- Evaluates on 100 random GSM8K test problems (seed=42)
- Extracts model answers from `\boxed{}`
- Writes per-question results to `gsm8k_evaluation_results.csv`
- Prints accuracy summary to console

**CSV columns:** `question_number`, `question`, `actual_answer`, `actual_solution`, `our_answer`, `our_solution`, `correct_or_not`

### 3. Testing Reward Functions

```bash
# Run all reward function tests
python reward_function_testing/test_reward_functions.py

# Run only a specific reward (e.g. reward #3 — reasoning_completeness)
python reward_function_testing/test_reward_functions.py -r 3
```

Each test prints a per-completion breakdown showing diagnostic values (extracted answers, operator counts, transition words found, line uniqueness ratios, etc.) and the final reward score — making it easy to verify and tune reward behavior manually.

**To test your own inputs**, open [`reward_function_testing/test_reward_functions.py`](reward_function_testing/test_reward_functions.py) and edit the `completions` (and `target_answer`/`baseline_trace` for the relevant rewards) list inside the relevant `test_*()` function.

---

## 🏗️ Architecture

```
Dataset (DeepMath-103K, 7k samples)
        │
        ▼
Stratified Sampling by Difficulty
        │
        ▼
Trace Selection (shortest ≤ 4096 tokens per problem)
        │
        ▼
Prompt Formatting (system prompt + user question → chat template)
        │
        ▼
GRPO Training Loop
  ├── Policy: Llama-3.2-1B + LoRA (4-bit QLoRA)
  ├── Generations per step: 4
  └── Reward: weighted sum of 11 functions
        │
        ▼
Checkpoint (every 25 steps) → Hugging Face Hub
```

---

## 📊 Dataset Details

**DeepMath-103K** — a dataset of competition-level math problems with difficulty ratings and multiple R1-style reasoning traces.

- **Sampling:** Stratified by difficulty level (1–10) to ensure balanced coverage
- **Trace selection:** Among the 3 candidate traces per problem, the shortest one that fits within 4096 tokens is selected as the reference (`baseline_trace`)
- **Final size:** 7,000 examples
- **Baseline trace use:** The selected trace is used at training time by `baseline_trace_length_penalty` and `intermediate_value_overlap_reward` to anchor the model's reasoning toward the reference solution's conciseness and intermediate values

---

## 📝 Notes

- `signal.SIGALRM` is used to enforce a 1-second timeout on SymPy symbolic equivalence checks during reward computation — this prevents slow LaTeX parsing from stalling training on edge cases.
- The `loop_penalty` uses sliding-window 15-gram frequency analysis, which is O(n) and safe for inference-time use.
- LoRA is applied to `q_proj`, `k_proj`, `v_proj`, `o_proj` only, keeping the parameter budget minimal for a 1B model.
- `extract_numeric_tokens` captures `\frac{a}{b}`, `\sqrt{a}`, `\sqrt[n]{a}`, integers, decimals, and simple ratios — all deduplicated before comparison.