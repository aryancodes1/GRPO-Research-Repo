# 🧠 GRPO Math Reasoning Fine-Tuning

Fine-tuning **Llama-3.2-1B-Instruct** with **Group Relative Policy Optimization (GRPO)** to produce structured, step-by-step mathematical reasoning — trained on the [DeepMath-103K](https://huggingface.co/datasets/zwhe99/DeepMath-103K) dataset.

> **Base Model:** [`AryanK123/Llama-3.2-1B-Instruct_SFT_Math-220kv00.04`](https://huggingface.co/AryanK123/Llama-3.2-1B-Instruct_SFT_Math-220kv00.04)  
> **GRPO Model (Hub):** [`AryanK123/Llama-3.2-1B-GRPO-DeepMath`](https://huggingface.co/AryanK123/Llama-3.2-1B-GRPO-DeepMath)

---

## 📌 Overview

This repo implements a GRPO reinforcement learning loop that teaches a 1B-parameter language model to:

1. **Think** — produce structured internal reasoning inside `<think>…</think>` tags
2. **Answer** — commit to a final answer enclosed in `\boxed{}`
3. **Self-regulate** — avoid pathological behaviors like looping, skipping reasoning, or leaking answers inside the think block

The training uses **10 custom reward functions** weighted to balance answer correctness, reasoning quality, format compliance, and anti-hacking penalties.

---

## 🗂️ Repository Structure

```
GRPO-Research-Repo/
├── grpo_train.py                       # Main training script (dataset prep + reward functions + GRPO loop)
├── grpo_eval.py                        # Evaluation script (GSM8K, 100-sample, outputs CSV)
├── reward_function_testing/
│   └── test_reward_functions.py        # Manual unit tests for all 10 reward functions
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

---

## ⚖️ Reward Functions

Ten reward functions are applied simultaneously during GRPO training. Each completion receives a weighted sum of their outputs.

| # | Function | Weight | Range | Purpose |
|---|----------|--------|-------|---------|
| 1 | `sympy_exact_match_reward` | **2.5** | `{0, 1}` | Primary correctness signal — exact or symbolic `\boxed{}` match via SymPy |
| 2 | `step_by_step_accuracy` | **1.5** | `{0, 0.5, 1}` | Checks for transition words (*therefore*, *since*, …) and `=` count |
| 3 | `reasoning_completeness` | **1.0** | `{0, 0.5, 1}` | Enforces ≥200-char think block with conclusion markers at the tail |
| 4 | `numeric_reasoning_depth` | **1.0** | `{0, 0.5, 1}` | Math operator density (`, -, *, /, \frac, \sqrt, …`) |
| 5 | `format_compliance_strict` | **0.5** | `{0, 1}` | Strict `<think>…</think>…\boxed{}` structural gatekeeper |
| 6 | `answer_in_thinking_penalty` | **1.0** | `{-1, 0}` | Penalizes `\boxed{}` leaking inside `<think>` |
| 7 | `no_thinking_penalty` | **1.0** | `{-1.5, 0}` | Penalizes missing or trivially short (`<50 chars`) think block |
| 8 | `extreme_length_penalty` | **1.0** | `{-0.5, 0}` | Penalizes completions >3500 chars (reward-hacking via padding) |
| 9 | `unclosed_think_penalty` | **2.0** | `{-2, 0}` | Heavy penalty for opening `<think>` but never closing it |
| 10 | `loop_penalty` | **1.5** | `{-1.5, 0}` | Detects repetitive n-gram loops and low line-uniqueness ratios |

### Reward Logic at a Glance

```
sympy_exact_match_reward:
  +1.0  ← \boxed{answer} matches target (string or symbolic via SymPy)
   0.0  ← no \boxed{}, or wrong answer

step_by_step_accuracy:
  +1.0  ← has transition word AND ≥ 3 '=' signs in <think>
  +0.5  ← has transition word OR ≥ 1 '=' sign
   0.0  ← neither, or no <think>

reasoning_completeness:
  +1.0  ← think ≥ 200 chars AND conclusion marker in last 200 chars
  +0.5  ← think ≥ 200 chars but no conclusion marker
   0.0  ← think < 200 chars, or no <think>

numeric_reasoning_depth:
  +1.0  ← > 30 math operators in <think>
  +0.5  ← > 10 math operators
   0.0  ← ≤ 10 operators, or no <think>

format_compliance_strict:
  +1.0  ← completion matches ^<think>.*</think>.*\boxed{.*}$
   0.0  ← any structural deviation

answer_in_thinking_penalty:
  -1.0  ← \boxed{} found inside <think>
   0.0  ← clean

no_thinking_penalty:
  -1.5  ← no <think> block, or think content < 50 chars
   0.0  ← sufficient reasoning present

extreme_length_penalty:
  -0.5  ← total completion > 3500 characters
   0.0  ← within limit

unclosed_think_penalty:
  -2.0  ← <think> opened but </think> never appears
   0.0  ← properly closed or no <think>

loop_penalty:
  -1.5  ← a 15-word sequence repeats > 3 times, OR
           < 50% of lines are unique (when > 10 lines)
   0.0  ← no looping detected
```

---

## 🛠️ Setup

### Prerequisites

- Python ≥ 3.10
- CUDA GPU (4-bit quantized, single GPU training)
- A Hugging Face account with write access

### Install Dependencies

```bash
pip install torch transformers datasets peft trl bitsandbytes sympy pandas numpy tqdm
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
- Runs GRPO with all 10 reward functions
- Checkpoints every 100 steps → pushes to Hugging Face Hub

**Key hyperparameters:**

| Parameter | Value |
|-----------|-------|
| Learning rate | `2e-5` (cosine decay) |
| Optimizer | `paged_adamw_8bit` |
| Batch size | `1` (grad accum = 4) |
| Generations per prompt | `4` |
| Max completion tokens | `4096` |
| Warmup steps | `10` |
| Precision | `fp16` |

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
# Run all 10 reward function tests
python reward_function_testing/test_reward_functions.py

# Run only a specific reward (e.g. reward #3 — reasoning_completeness)
python reward_function_testing/test_reward_functions.py -r 3
```

Each test prints a per-completion breakdown showing diagnostic values (extracted answers, operator counts, transition words found, line uniqueness ratios, etc.) and the final reward score — making it easy to verify and tune reward behavior manually.

**To test your own inputs**, open [`reward_function_testing/test_reward_functions.py`](reward_function_testing/test_reward_functions.py) and edit the `completions` (and `target_answer` for reward 1) list inside the relevant `test_*()` function.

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
  └── Reward: weighted sum of 10 functions
        │
        ▼
Checkpoint → Hugging Face Hub
```

---

## 📊 Dataset Details

**DeepMath-103K** — a dataset of competition-level math problems with difficulty ratings and multiple R1-style reasoning traces.

- **Sampling:** Stratified by difficulty level (1–10) to ensure balanced coverage
- **Trace selection:** Among the 3 candidate traces per problem, the shortest one that fits within 4096 tokens is selected as the reference
- **Final size:** 7,000 examples

---

## 📝 Notes

- `signal.SIGALRM` is used to enforce a 1-second timeout on SymPy symbolic equivalence checks during reward computation — this prevents slow LaTeX parsing from stalling training on edge cases.
- The `loop_penalty` uses sliding-window 15-gram frequency analysis, which is O(n) and safe for inference-time use.
- LoRA is applied to `q_proj`, `k_proj`, `v_proj`, `o_proj` only, keeping the parameter budget minimal for a 1B model.