"""
=============================================================================
  REWARD FUNCTION MANUAL TESTER
  File: reward_function_testing/test_reward_functions.py
=============================================================================
  HOW TO USE:
    1. Run this script directly:  python test_reward_functions.py
    2. Edit the INPUT PARAMETERS at the bottom of each test_*() function
       to supply your own completions / target answers.
    3. The script will print a detailed breakdown for each reward.

  REWARD FUNCTIONS TESTED (from grpo_train.py):
    1.  sympy_exact_match_reward
    2.  step_by_step_accuracy
    3.  reasoning_completeness
    4.  numeric_reasoning_depth
    5.  format_compliance_strict
    6.  answer_in_thinking_penalty
    7.  no_thinking_penalty
    8.  extreme_length_penalty
    9.  unclosed_think_penalty
    10. loop_penalty
=============================================================================
"""

import re
import sys
import os

# ── Allow running from any working directory ──────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── SymPy helpers (copied verbatim from grpo_train.py) ───────────────────────
import signal
try:
    from sympy import simplify
    from sympy.parsing.latex import parse_latex
    from sympy.parsing.latex.errors import LaTeXParsingError
    SYMPY_AVAILABLE = True
except ImportError:
    SYMPY_AVAILABLE = False
    print("[WARNING] sympy not installed. sympy_exact_match_reward will always fall "
          "back to exact-string matching.\n")


class TimeoutException(Exception):
    pass


def timeout_handler(signum, frame):
    raise TimeoutException("SymPy parsing timed out.")


def check_sympy_equivalence(model_expr: str, target_expr: str, timeout: int = 1) -> bool:
    if not SYMPY_AVAILABLE:
        return False
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(timeout)
    try:
        sym_model = parse_latex(model_expr)
        sym_target = parse_latex(target_expr)
        difference = simplify(sym_model - sym_target)
        is_equivalent = (difference == 0)
        signal.alarm(0)
        return is_equivalent
    except (TimeoutException, Exception):
        signal.alarm(0)
        return False


# ── Reward function implementations (copied verbatim from grpo_train.py) ─────

def sympy_exact_match_reward(completions, target_answer, **kwargs):
    rewards = []
    for comp, target in zip(completions, target_answer):
        matches = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", comp)
        model_extracted = matches[-1].strip() if matches else ""
        target_clean = str(target).strip()
        target_matches = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", target_clean)
        if target_matches:
            target_clean = target_matches[-1].strip()
        if not model_extracted:
            rewards.append(0.0)
            continue
        if model_extracted == target_clean:
            rewards.append(1.0)
            continue
        if check_sympy_equivalence(model_extracted, target_clean, timeout=1):
            rewards.append(1.0)
        else:
            rewards.append(0.0)
    return rewards


def step_by_step_accuracy(completions, **kwargs):
    rewards = []
    transitions = ["therefore", "thus", "hence", "so", "since", "because", "implies", "let", "assume"]
    for comp in completions:
        think_match = re.search(r"<think>(.*?)</think>", comp, re.DOTALL)
        if not think_match:
            rewards.append(0.0)
            continue
        think_text = think_match.group(1).lower()
        has_transitions = any(word in think_text for word in transitions)
        eq_count = think_text.count("=")
        if has_transitions and eq_count >= 3:
            rewards.append(1.0)
        elif has_transitions or eq_count >= 1:
            rewards.append(0.5)
        else:
            rewards.append(0.0)
    return rewards


def reasoning_completeness(completions, **kwargs):
    rewards = []
    conclusion_markers = ["finally", "conclude", "in conclusion", "solution is", "answer is", "so", "we get"]
    for comp in completions:
        think_match = re.search(r"<think>(.*?)</think>", comp, re.DOTALL)
        if not think_match:
            rewards.append(0.0)
            continue
        think_text = think_match.group(1).strip()
        if len(think_text) < 200:
            rewards.append(0.0)
            continue
        tail = think_text[-200:].lower()
        if any(marker in tail for marker in conclusion_markers):
            rewards.append(1.0)
        else:
            rewards.append(0.5)
    return rewards


def numeric_reasoning_depth(completions, **kwargs):
    rewards = []
    math_ops = {'+', '-', '*', '/', '^', '\\sqrt', '\\frac', '_{', '^{'}
    for comp in completions:
        think_match = re.search(r"<think>(.*?)</think>", comp, re.DOTALL)
        if not think_match:
            rewards.append(0.0)
            continue
        think_text = think_match.group(1)
        op_count = sum(think_text.count(op) for op in math_ops)
        if op_count > 30:
            rewards.append(1.0)
        elif op_count > 10:
            rewards.append(0.5)
        else:
            rewards.append(0.0)
    return rewards


def format_compliance_strict(completions, **kwargs):
    rewards = []
    strict_pattern = re.compile(r"^<think>\n?.*?\n?</think>\n?.*\\boxed\{.*\}$", re.DOTALL)
    for comp in completions:
        if strict_pattern.match(comp.strip()):
            rewards.append(1.0)
        else:
            rewards.append(0.0)
    return rewards


def answer_in_thinking_penalty(completions, **kwargs):
    rewards = []
    for comp in completions:
        think_match = re.search(r"<think>(.*?)</think>", comp, re.DOTALL)
        if think_match and "\\boxed{" in think_match.group(1):
            rewards.append(-1.0)
        else:
            rewards.append(0.0)
    return rewards


def no_thinking_penalty(completions, **kwargs):
    rewards = []
    for comp in completions:
        think_match = re.search(r"<think>(.*?)</think>", comp, re.DOTALL)
        if not think_match or len(think_match.group(1).strip()) < 50:
            rewards.append(-1.5)
        else:
            rewards.append(0.0)
    return rewards


def extreme_length_penalty(completions, **kwargs):
    rewards = []
    for comp in completions:
        if len(comp) > 3500:
            rewards.append(-0.5)
        else:
            rewards.append(0.0)
    return rewards


def unclosed_think_penalty(completions, **kwargs):
    rewards = []
    for comp in completions:
        if "<think>" in comp and "</think>" not in comp:
            rewards.append(-2.0)
        else:
            rewards.append(0.0)
    return rewards


def loop_penalty(completions, **kwargs):
    rewards = []
    for comp in completions:
        think_match = re.search(r"<think>(.*?)</think>", comp, re.DOTALL)
        if not think_match:
            rewards.append(0.0)
            continue
        text = think_match.group(1).strip().lower()
        lines = [line.strip() for line in text.split('\n') if len(line.strip()) > 10]
        line_repetition_ratio = 1.0
        if len(lines) > 10:
            unique_lines = set(lines)
            line_repetition_ratio = len(unique_lines) / len(lines)
        words = text.split()
        n = 15
        max_repetition_count = 0
        if len(words) >= n:
            ngrams = [" ".join(words[i:i+n]) for i in range(len(words)-n+1)]
            ngram_counts = {}
            for ng in ngrams:
                ngram_counts[ng] = ngram_counts.get(ng, 0) + 1
            max_repetition_count = max(ngram_counts.values())
        if max_repetition_count > 3 or (len(lines) > 10 and line_repetition_ratio < 0.5):
            rewards.append(-1.5)
        else:
            rewards.append(0.0)
    return rewards


# =============================================================================
#  PRETTY-PRINT HELPER
# =============================================================================

def _print_header(title: str):
    width = 70
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def _print_result(idx: int, completion: str, reward: float, details: dict = None):
    print(f"\n  [Completion {idx + 1}]")
    # Show a short preview of the completion (first 120 chars)
    preview = completion[:120].replace("\n", "\\n")
    print(f"    Preview  : {preview!r}{'...' if len(completion) > 120 else ''}")
    if details:
        for k, v in details.items():
            print(f"    {k:<14}: {v}")
    print(f"  >>> Reward = {reward:+.2f}")


# =============================================================================
#  TEST FUNCTIONS - EDIT THE INPUT PARAMETERS INSIDE EACH FUNCTION
# =============================================================================

def test_sympy_exact_match_reward():
    """
    Reward: +1.0 if model's \\boxed{} matches target (string or symbolic), else 0.0
    ---------------------------------------------------------------------------
    EDIT `completions` and `target_answer` to test your own cases.
    Each completion is paired with the corresponding target_answer at the same index.
    """
    _print_header("REWARD 1 -- sympy_exact_match_reward")

    # =====================================================================
    # EDIT INPUT PARAMETERS BELOW
    # =====================================================================
    completions = [
        # CASE 1: Exact string match -> expect +1.0
        "<think>Let x = 2.</think>\nThe answer is \\boxed{42}",

        # CASE 2: Symbolic equivalence (\\frac{1}{2} == 0.5) -> expect +1.0
        "<think>Half of one.</think>\nAnswer: \\boxed{\\frac{1}{2}}",

        # CASE 3: Wrong answer -> expect 0.0
        "<think>I think it's 3.</think>\n\\boxed{3}",

        # CASE 4: No \\boxed{} at all -> expect 0.0
        "<think>I forgot to box.</think>\nThe answer is 42.",
    ]
    target_answer = [
        "42",           # pair with completion 1
        "0.5",          # pair with completion 2 (symbolic check)
        "42",           # pair with completion 3
        "42",           # pair with completion 4
    ]
    # =====================================================================
    # END EDIT
    # =====================================================================

    rewards = sympy_exact_match_reward(completions, target_answer)
    for i, (comp, tgt, r) in enumerate(zip(completions, target_answer, rewards)):
        boxed = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", comp)
        extracted = boxed[-1].strip() if boxed else "(none)"
        _print_result(i, comp, r, {
            "Target"       : tgt,
            "Extracted"    : extracted,
        })


# -----------------------------------------------------------------------------

def test_step_by_step_accuracy():
    """
    Reward: +1.0 (transitions AND >=3 '='), +0.5 (either), 0.0 (neither / no <think>)
    ---------------------------------------------------------------------------
    EDIT `completions` to test your own cases.
    """
    _print_header("REWARD 2 -- step_by_step_accuracy")

    TRANSITIONS = ["therefore", "thus", "hence", "so", "since", "because", "implies", "let", "assume"]

    # =====================================================================
    # EDIT INPUT PARAMETERS BELOW
    # =====================================================================
    completions = [
        # CASE 1: Has transitions + 3 '=' -> expect +1.0
        "<think>Let x = 1. Since x = 1, therefore y = 2 and z = 3.</think>\n\\boxed{6}",

        # CASE 2: Has transitions but only 1 '=' -> expect +0.5
        "<think>Thus x = 2.</think>\n\\boxed{2}",

        # CASE 3: Has '=' signs but no transition words -> expect +0.5
        "<think>x = 1, y = 2, z = 3</think>\n\\boxed{6}",

        # CASE 4: No transitions, no '=' -> expect 0.0
        "<think>I am guessing the answer is six.</think>\n\\boxed{6}",

        # CASE 5: No <think> block at all -> expect 0.0
        "The answer is \\boxed{6}",
    ]
    # =====================================================================
    # END EDIT
    # =====================================================================

    rewards = step_by_step_accuracy(completions)
    for i, (comp, r) in enumerate(zip(completions, rewards)):
        think_match = re.search(r"<think>(.*?)</think>", comp, re.DOTALL)
        if think_match:
            t = think_match.group(1).lower()
            found_transitions = [w for w in TRANSITIONS if w in t]
            eq_count = t.count("=")
        else:
            found_transitions, eq_count = [], 0
        _print_result(i, comp, r, {
            "Transitions"  : found_transitions or "(none)",
            "'=' count"    : eq_count,
        })


# -----------------------------------------------------------------------------

def test_reasoning_completeness():
    """
    Reward: +1.0 (conclusion marker in last 200 chars), +0.5 (long enough but no marker),
            0.0 (no <think> or <200 chars)
    ---------------------------------------------------------------------------
    EDIT `completions` to test your own cases.
    """
    _print_header("REWARD 3 -- reasoning_completeness")

    MARKERS = ["finally", "conclude", "in conclusion", "solution is", "answer is", "so", "we get"]

    # =====================================================================
    # EDIT INPUT PARAMETERS BELOW
    # =====================================================================
    completions = [
        # CASE 1: Long think block with conclusion marker at end -> expect +1.0
        (
            "<think>"
            + "We start by assuming the problem has a solution. " * 6
            + "After careful analysis we get the value. "
            + "The answer is 42."
            + "</think>\n\\boxed{42}"
        ),

        # CASE 2: Long think block but no conclusion marker -> expect +0.5
        (
            "<think>"
            + "Calculating step by step through the algebra. " * 6
            + "Quite tricky to compute directly."
            + "</think>\n\\boxed{42}"
        ),

        # CASE 3: Think block < 200 chars -> expect 0.0
        "<think>Short reasoning.</think>\n\\boxed{42}",

        # CASE 4: No <think> block -> expect 0.0
        "The answer is \\boxed{42}",
    ]
    # =====================================================================
    # END EDIT
    # =====================================================================

    rewards = reasoning_completeness(completions)
    for i, (comp, r) in enumerate(zip(completions, rewards)):
        think_match = re.search(r"<think>(.*?)</think>", comp, re.DOTALL)
        if think_match:
            t = think_match.group(1).strip()
            tail = t[-200:].lower()
            found_markers = [m for m in MARKERS if m in tail]
            length = len(t)
        else:
            found_markers, length = [], 0
        _print_result(i, comp, r, {
            "Think length"  : f"{length} chars (need >= 200)",
            "Tail markers"  : found_markers or "(none)",
        })


# -----------------------------------------------------------------------------

def test_numeric_reasoning_depth():
    """
    Reward: +1.0 (>30 math ops), +0.5 (>10 ops), 0.0 (<=10 or no <think>)
    ---------------------------------------------------------------------------
    EDIT `completions` to test your own cases.
    """
    _print_header("REWARD 4 -- numeric_reasoning_depth")

    MATH_OPS = {'+', '-', '*', '/', '^', '\\sqrt', '\\frac', '_{', '^{'}

    # =====================================================================
    # EDIT INPUT PARAMETERS BELOW
    # =====================================================================
    completions = [
        # CASE 1: Many math operators -> expect +1.0
        (
            "<think>"
            "x = a + b - c * d / e ^ 2 + \\frac{1}{2} + \\sqrt{3} + _{n} + ^{k} "
            "+ 1 + 2 - 3 * 4 / 5 ^ 6 + \\frac{7}{8} + \\sqrt{9} + _{m} + ^{j} "
            "+ a + b - c * d / e + f ^ 2 + \\sqrt{16} "
            "</think>\n\\boxed{42}"
        ),

        # CASE 2: Moderate operators (11-30) -> expect +0.5
        (
            "<think>"
            "x = 1 + 2 - 3 * 4 / 5, then y = a ^ b + c - d / e + f * g + h + i"
            "</think>\n\\boxed{42}"
        ),

        # CASE 3: Barely any math -> expect 0.0
        "<think>The answer could be forty two.</think>\n\\boxed{42}",

        # CASE 4: No <think> -> expect 0.0
        "Direct answer \\boxed{42}",
    ]
    # =====================================================================
    # END EDIT
    # =====================================================================

    rewards = numeric_reasoning_depth(completions)
    for i, (comp, r) in enumerate(zip(completions, rewards)):
        think_match = re.search(r"<think>(.*?)</think>", comp, re.DOTALL)
        if think_match:
            t = think_match.group(1)
            op_count = sum(t.count(op) for op in MATH_OPS)
        else:
            op_count = 0
        _print_result(i, comp, r, {
            "Math op count" : f"{op_count} (>30 -> 1.0, >10 -> 0.5, else 0.0)",
        })


# -----------------------------------------------------------------------------

def test_format_compliance_strict():
    """
    Reward: +1.0 if exactly <think>...</think>...\\boxed{...} (nothing before <think>),
            else 0.0
    ---------------------------------------------------------------------------
    EDIT `completions` to test your own cases.
    """
    _print_header("REWARD 5 -- format_compliance_strict")

    PATTERN = re.compile(r"^<think>\n?.*?\n?</think>\n?.*\\boxed\{.*\}$", re.DOTALL)

    # =====================================================================
    # EDIT INPUT PARAMETERS BELOW
    # =====================================================================
    completions = [
        # CASE 1: Perfect format -> expect +1.0
        "<think>\nI will calculate this step by step.\n</think>\nThe answer is \\boxed{42}",

        # CASE 2: Extra prefix text before <think> -> expect 0.0
        "Sure! <think>Some reasoning.</think>\n\\boxed{42}",

        # CASE 3: Missing \\boxed{} -> expect 0.0
        "<think>Some reasoning.</think>\nThe answer is 42",

        # CASE 4: No </think> closing tag -> expect 0.0
        "<think>Unclosed thinking...\n\\boxed{42}",

        # CASE 5: Minimal valid format -> expect +1.0
        "<think>x = 2</think>\n\\boxed{2}",
    ]
    # =====================================================================
    # END EDIT
    # =====================================================================

    rewards = format_compliance_strict(completions)
    for i, (comp, r) in enumerate(zip(completions, rewards)):
        matched = bool(PATTERN.match(comp.strip()))
        _print_result(i, comp, r, {
            "Regex match"   : matched,
        })


# -----------------------------------------------------------------------------

def test_answer_in_thinking_penalty():
    """
    Reward: -1.0 if \\boxed{} appears inside <think> tags, else 0.0
    ---------------------------------------------------------------------------
    EDIT `completions` to test your own cases.
    """
    _print_header("REWARD 6 -- answer_in_thinking_penalty")

    # =====================================================================
    # EDIT INPUT PARAMETERS BELOW
    # =====================================================================
    completions = [
        # CASE 1: \\boxed{} inside <think> -> expect -1.0
        "<think>I think the answer is \\boxed{42}.</think>\n\\boxed{42}",

        # CASE 2: \\boxed{} only outside <think> -> expect 0.0
        "<think>Let me reason this out...</think>\n\\boxed{42}",

        # CASE 3: No <think> block at all -> expect 0.0
        "\\boxed{42}",

        # CASE 4: <think> block but no \\boxed{} anywhere inside it -> expect 0.0
        "<think>x + y = 5, so x = 3.</think>\n\\boxed{3}",
    ]
    # =====================================================================
    # END EDIT
    # =====================================================================

    rewards = answer_in_thinking_penalty(completions)
    for i, (comp, r) in enumerate(zip(completions, rewards)):
        think_match = re.search(r"<think>(.*?)</think>", comp, re.DOTALL)
        boxed_in_think = (think_match is not None) and ("\\boxed{" in think_match.group(1))
        _print_result(i, comp, r, {
            "\\boxed in <think>" : boxed_in_think,
        })


# -----------------------------------------------------------------------------

def test_no_thinking_penalty():
    """
    Reward: -1.5 if no <think> block or think content < 50 chars, else 0.0
    ---------------------------------------------------------------------------
    EDIT `completions` to test your own cases.
    """
    _print_header("REWARD 7 -- no_thinking_penalty")

    # =====================================================================
    # EDIT INPUT PARAMETERS BELOW
    # =====================================================================
    completions = [
        # CASE 1: No <think> block -> expect -1.5
        "The answer is \\boxed{42}",

        # CASE 2: Think block present but < 50 chars -> expect -1.5
        "<think>Short.</think>\n\\boxed{42}",

        # CASE 3: Think block >= 50 chars -> expect 0.0
        "<think>This is a reasoning block that contains well over fifty characters.</think>\n\\boxed{42}",

        # CASE 4: Exactly 50 chars of content -> expect 0.0
        "<think>" + "x" * 50 + "</think>\n\\boxed{42}",
    ]
    # =====================================================================
    # END EDIT
    # =====================================================================

    rewards = no_thinking_penalty(completions)
    for i, (comp, r) in enumerate(zip(completions, rewards)):
        think_match = re.search(r"<think>(.*?)</think>", comp, re.DOTALL)
        think_len = len(think_match.group(1).strip()) if think_match else 0
        _print_result(i, comp, r, {
            "Think length"  : f"{think_len} chars (need >= 50)",
        })


# -----------------------------------------------------------------------------

def test_extreme_length_penalty():
    """
    Reward: -0.5 if total completion length > 3500 chars, else 0.0
    ---------------------------------------------------------------------------
    EDIT `completions` to test your own cases.
    """
    _print_header("REWARD 8 -- extreme_length_penalty")

    # =====================================================================
    # EDIT INPUT PARAMETERS BELOW
    # =====================================================================
    completions = [
        # CASE 1: Short completion -> expect 0.0
        "<think>Short.</think>\n\\boxed{42}",

        # CASE 2: Exactly at the limit (3500 chars) -> expect 0.0  (not strictly >)
        "x" * 3500,

        # CASE 3: One character over the limit -> expect -0.5
        "x" * 3501,

        # CASE 4: Extremely long -> expect -0.5
        "<think>" + "This is a very long reasoning step. " * 150 + "</think>\n\\boxed{42}",
    ]
    # =====================================================================
    # END EDIT
    # =====================================================================

    rewards = extreme_length_penalty(completions)
    for i, (comp, r) in enumerate(zip(completions, rewards)):
        _print_result(i, comp, r, {
            "Total length"  : f"{len(comp)} chars (limit: >3500 triggers penalty)",
        })


# -----------------------------------------------------------------------------

def test_unclosed_think_penalty():
    """
    Reward: -2.0 if <think> present but </think> is missing, else 0.0
    ---------------------------------------------------------------------------
    EDIT `completions` to test your own cases.
    """
    _print_header("REWARD 9 -- unclosed_think_penalty")

    # =====================================================================
    # EDIT INPUT PARAMETERS BELOW
    # =====================================================================
    completions = [
        # CASE 1: Properly closed -> expect 0.0
        "<think>Let me reason.</think>\n\\boxed{42}",

        # CASE 2: Opened but never closed -> expect -2.0
        "<think>I started reasoning but never finished...",

        # CASE 3: No <think> at all -> expect 0.0
        "Just the answer: \\boxed{42}",

        # CASE 4: Multiple <think> openings, one close -> expect 0.0
        #  (only checks for presence of both strings, not nesting balance)
        "<think>First.<think>Second.</think>\n\\boxed{42}",
    ]
    # =====================================================================
    # END EDIT
    # =====================================================================

    rewards = unclosed_think_penalty(completions)
    for i, (comp, r) in enumerate(zip(completions, rewards)):
        has_open  = "<think>" in comp
        has_close = "</think>" in comp
        _print_result(i, comp, r, {
            "Has <think>"   : has_open,
            "Has </think>"  : has_close,
        })


# -----------------------------------------------------------------------------

def test_loop_penalty():
    """
    Reward: -1.5 if >3 repeated 15-word n-grams OR <50% unique lines (when >10 lines),
            else 0.0
    ---------------------------------------------------------------------------
    EDIT `completions` to test your own cases.
    """
    _print_header("REWARD 10 -- loop_penalty")

    # =====================================================================
    # EDIT INPUT PARAMETERS BELOW
    # =====================================================================
    REPEATED_PHRASE = "we compute x plus y divided by z which gives us the final value equal to"

    completions = [
        # CASE 1: Looping 15-word n-gram (repeated 4+ times) -> expect -1.5
        (
            "<think>"
            + (REPEATED_PHRASE + " forty two.\n") * 5
            + "</think>\n\\boxed{42}"
        ),

        # CASE 2: Normal varied reasoning -> expect 0.0
        (
            "<think>"
            "First we identify the variable x.\n"
            "Then we substitute into the equation.\n"
            "We simplify the resulting expression.\n"
            "By factoring we find x equals three.\n"
            "Substituting back confirms the result.\n"
            "The final answer is therefore forty two.\n"
            "</think>\n\\boxed{42}"
        ),

        # CASE 3: Many lines but < 50% unique (line repetition loop) -> expect -1.5
        (
            "<think>"
            + "\n".join(["repeating line that is long enough to trigger the check"] * 15
                        + ["this is a different line added for variety that is long enough"])
            + "\n</think>\n\\boxed{42}"
        ),

        # CASE 4: No <think> block -> expect 0.0
        "Direct answer \\boxed{42}",
    ]
    # =====================================================================
    # END EDIT
    # =====================================================================

    rewards = loop_penalty(completions)
    for i, (comp, r) in enumerate(zip(completions, rewards)):
        think_match = re.search(r"<think>(.*?)</think>", comp, re.DOTALL)
        if think_match:
            text = think_match.group(1).strip().lower()
            lines = [l.strip() for l in text.split('\n') if len(l.strip()) > 10]
            unique_ratio = len(set(lines)) / len(lines) if lines else 1.0
            words = text.split()
            n = 15
            max_rep = 0
            if len(words) >= n:
                ngrams = [" ".join(words[i:i+n]) for i in range(len(words)-n+1)]
                counts = {}
                for ng in ngrams:
                    counts[ng] = counts.get(ng, 0) + 1
                max_rep = max(counts.values())
        else:
            lines, unique_ratio, max_rep = [], 1.0, 0

        _print_result(i, comp, r, {
            "Line count"     : len(lines),
            "Unique ratio"   : f"{unique_ratio:.2f} (need >= 0.5 when >10 lines)",
            "Max n-gram rep" : f"{max_rep} (need <= 3)",
        })


# =============================================================================
#  RUN ALL TESTS
# =============================================================================

def test_check_sympy_equivalence():
    """
    Directly tests the check_sympy_equivalence() helper used inside sympy_exact_match_reward.
    This lets you verify that SymPy is installed and working correctly, and that the
    mathematical equivalence logic handles edge cases (fractions, roots, timeout bait, bad LaTeX).
    ---------------------------------------------------------------------------
    EDIT `pairs` to test your own LaTeX expression pairs.
    Each entry is (model_expr, target_expr, expected_result).
    """
    _print_header("HELPER -- check_sympy_equivalence (direct test)")

    if not SYMPY_AVAILABLE:
        print("  [SKIPPED] sympy is not installed.")
        return

    # Check whether the antlr4 backend required by parse_latex is available
    try:
        import importlib
        importlib.import_module("antlr4.error.ErrorListener")
        antlr4_ok = True
    except ImportError:
        antlr4_ok = False

    if not antlr4_ok:
        print()
        print("  [WARNING] antlr4 is NOT installed — parse_latex() cannot parse LaTeX.")
        print("  All check_sympy_equivalence() calls will return False regardless of input.")
        print("  sympy_exact_match_reward is currently running on EXACT STRING MATCH ONLY.")
        print()
        print("  Fix: pip install antlr4-python3-runtime==4.11")
        print()

    pairs = [
        # CASE 1: Identical expressions -> expect True
        ("42",             "42",            True),

        # CASE 2: Fraction equivalent to decimal -> expect True
        (r"\frac{1}{2}",   "0.5",           True),

        # CASE 3: Algebraically equivalent forms -> expect True
        (r"x^2 - 1",       r"(x-1)(x+1)",  True),

        # CASE 4: Equivalent square root forms -> expect True
        (r"\sqrt{4}",      "2",             True),

        # CASE 5: Clearly not equal -> expect False
        ("3",              "42",            False),

        # CASE 6: Not equal fractions -> expect False
        (r"\frac{1}{3}",   r"\frac{1}{4}",  False),

        # CASE 7: Deliberately bad LaTeX (should fail gracefully -> False)
        (r"\invalid{{{",   "42",            False),

        # CASE 8: Timeout bait -- extremely complex expression (should hit timeout -> False)
        # Uncomment to test, but note it will always take ~1s
        # (r"\sum_{n=1}^{\infty} \frac{1}{n^2}", r"\frac{\pi^2}{6}", True),
    ]
    # =====================================================================
    # END EDIT
    # =====================================================================

    print()
    all_passed = True
    for i, (model_expr, target_expr, expected) in enumerate(pairs):
        result = check_sympy_equivalence(model_expr, target_expr, timeout=1)
        status = "PASS" if result == expected else "FAIL"
        if status == "FAIL":
            all_passed = False
        print(
            f"  [{i+1}] {status}  "
            f"model={model_expr!r:25}  target={target_expr!r:20}  "
            f"got={result}  expected={expected}"
        )

    print()
    print(f"  Result: {'ALL PASSED' if all_passed else 'SOME FAILED'}")


# =============================================================================
#  TEST REGISTRY
# =============================================================================

ALL_TESTS = [
    test_check_sympy_equivalence,
    test_sympy_exact_match_reward,
    test_step_by_step_accuracy,
    test_reasoning_completeness,
    test_numeric_reasoning_depth,
    test_format_compliance_strict,
    test_answer_in_thinking_penalty,
    test_no_thinking_penalty,
    test_extreme_length_penalty,
    test_unclosed_think_penalty,
    test_loop_penalty,
]

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Manually test GRPO reward functions.")
    parser.add_argument(
        "--reward", "-r",
        type=int,
        choices=range(1, len(ALL_TESTS) + 1),
        metavar=f"[1-{len(ALL_TESTS)}]",
        help=(
            "Run only a specific test by its number (1=sympy_helper, 2-11=reward functions). "
            "Omit to run all tests."
        ),
    )
    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("         GRPO REWARD FUNCTION MANUAL TESTER")
    print("=" * 70)

    if args.reward:
        ALL_TESTS[args.reward - 1]()
    else:
        for test_fn in ALL_TESTS:
            test_fn()

    print("\n" + "=" * 70)
    print("  All tests complete.")
    print("=" * 70 + "\n")
