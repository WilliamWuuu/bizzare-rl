"""Math-Verify integration for enhanced answer verification.

Requires: pip install math-verify
"""

try:
    from math_verify.errors import TimeoutException
    from math_verify.metric import math_metric
    from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig
except ImportError:
    math_metric = None
    TimeoutException = Exception


def compute_score(model_output: str, ground_truth: str, timeout_score: float = 0.0) -> float:
    """Verify model output against ground truth using the Math-Verify library.

    Args:
        model_output: The model's output string.
        ground_truth: The expected answer string.
        timeout_score: Score to return on timeout.

    Returns:
        Verification score (1.0 for match, 0.0 otherwise).
    """
    if math_metric is None:
        raise ImportError("math-verify is not installed. Install it with: pip install math-verify")

    verify_func = math_metric(
        gold_extraction_target=(LatexExtractionConfig(),),
        pred_extraction_target=(ExprExtractionConfig(), LatexExtractionConfig()),
    )
    ret_score = 0.0

    ground_truth_boxed = "\\boxed{" + ground_truth + "}"
    try:
        ret_score, _ = verify_func([ground_truth_boxed], [model_output])
    except TimeoutException:
        ret_score = timeout_score
    except Exception:
        pass

    return ret_score
