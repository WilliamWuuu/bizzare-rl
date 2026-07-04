"""DAPO-style math verification with binary reward (+1/-1).

Uses Minerva-style normalization and strict \\boxed{} extraction.
Adapted from EleutherAI/lm-evaluation-harness hendrycks_math utilities.
"""

import re
from typing import Optional

SUBSTITUTIONS = [
    ("an ", ""),
    ("a ", ""),
    (".$", "$"),
    ("\\$", ""),
    (r"\ ", ""),
    (" ", ""),
    ("mbox", "text"),
    (",\\text{and}", ","),
    ("\\text{and}", ","),
    ("\\text{m}", "\\text{}"),
]

REMOVED_EXPRESSIONS = [
    "square", "ways", "integers", "dollars", "mph", "inches", "hours",
    "km", "units", "\\ldots", "sue", "points", "feet", "minutes",
    "digits", "cents", "degrees", "cm", "gm", "pounds", "meters",
    "meals", "edges", "students", "childrentickets", "multiples",
    "\\text{s}", "\\text{.}", "\\text{\ns}", "\\text{}^2", "\\text{}^3",
    "\\text{\n}", "\\text{}", r"\mathrm{th}", r"^\circ", r"^{\circ}",
    r"\;", r",\!", "{,}", '"', "\\dots",
]


def last_boxed_only_string(string: str) -> Optional[str]:
    """Extract the last LaTeX \\boxed{...} expression from a string."""
    idx = string.rfind("\\boxed{")
    if idx < 0:
        return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    return string[idx : right_brace_idx + 1] if right_brace_idx is not None else None


def remove_boxed(s: str) -> str:
    """Extract content from \\boxed{content}."""
    left = "\\boxed{"
    assert s[: len(left)] == left, f"box error: {s}"
    assert s[-1] == "}", f"box error: {s}"
    return s[len(left):-1]


def normalize_final_answer(final_answer: str) -> str:
    """Normalize a final answer to a quantitative reasoning question."""
    final_answer = final_answer.split("=")[-1]

    for before, after in SUBSTITUTIONS:
        final_answer = final_answer.replace(before, after)
    for expr in REMOVED_EXPRESSIONS:
        final_answer = final_answer.replace(expr, "")

    final_answer = re.sub(r"(.*?)(\$)(.*?)(\$)(.*)", "$\\3$", final_answer)
    final_answer = re.sub(r"(\\text\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\textbf\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\overline\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\boxed\{)(.*)(\})", "\\2", final_answer)

    final_answer = re.sub(r"(frac)([^{])(.)", "frac{\\2}{\\3}", final_answer)
    final_answer = re.sub(r"(sqrt)([^{])", "sqrt{\\2}", final_answer)
    final_answer = final_answer.replace("$", "")

    if final_answer.replace(",", "").isdigit():
        final_answer = final_answer.replace(",", "")

    return final_answer.strip()


def is_correct_strict_box(
    pred: str,
    gt: str,
    pause_tokens_index: Optional[list] = None,
) -> tuple:
    """Check correctness using strict \\boxed{} extraction from the tail of the prediction.

    Returns:
        (1 if correct else -1, extracted_prediction)
    """
    if pause_tokens_index is not None:
        assert len(pause_tokens_index) == 4
        pred = pred[pause_tokens_index[-1] - 100:]
    else:
        pred = pred[-100:]

    boxed_pred = last_boxed_only_string(pred)
    extracted_pred = remove_boxed(boxed_pred) if boxed_pred is not None else None

    return (1 if extracted_pred == gt else -1), extracted_pred


def compute_score(
    solution_str: str,
    ground_truth: str,
    strict_box_verify: bool = True,
    pause_tokens_index: Optional[list] = None,
) -> dict:
    """Compute DAPO-style reward score.

    Returns:
        Dict with keys: score (+1.0 or -1.0), acc (bool), pred (str or None).
    """
    solution_str = solution_str[-300:]

    if strict_box_verify:
        correct, pred = is_correct_strict_box(solution_str, ground_truth, pause_tokens_index)
    else:
        match = re.findall(r"(?i)Answer\s*:\s*([^\n]+)", solution_str)
        extracted_answer = match[-1] if match else "[INVALID]"
        pred = normalize_final_answer(extracted_answer)
        gt = normalize_final_answer(ground_truth)
        correct = 1 if pred == gt else -1

    return {
        "score": 1.0 if correct == 1 else -1.0,
        "acc": correct == 1,
        "pred": pred,
    }
