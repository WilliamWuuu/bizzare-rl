"""Default reward scoring dispatcher.

Routes data_source to the appropriate scoring module.
"""

from . import math, math_dapo, math_verify


def default_compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict = None,
) -> float:
    """Compute the score for a given solution based on the data source.

    Args:
        data_source: Dataset identifier that determines the scoring method.
        solution_str: The solution string to evaluate.
        ground_truth: The ground truth answer for comparison.
        extra_info: Additional information for scoring.

    Returns:
        The computed score as a float, or a dict with score details.
    """
    if data_source in [
        "MATH",
        "lighteval/MATH",
        "DigitalLearningGmbH/MATH-lighteval",
        "AIME24",
        "AIME25",
        "AMC23",
        "MATH-500",
        "Minerva",
        "Olympiad-Bench",
        "BRUMO25",
        "CMIMC25",
        "HMMT25",
    ]:
        return math_verify.compute_score(solution_str, ground_truth)
    elif data_source == "math_dapo" or data_source.startswith("aime"):
        return math_dapo.compute_score(solution_str, ground_truth)
    else:
        raise NotImplementedError(f"Reward function is not implemented for data_source={data_source!r}")


__all__ = ["default_compute_score"]
