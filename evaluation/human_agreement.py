"""
Human vs. LLM-as-Judge Agreement Analysis.
Calculates statistical correlation and error metrics between human annotations
and LLM Judge ratings:
- Pearson correlation (r)
- Spearman rank correlation (rho)
- Mean Absolute Error (MAE)
- Percentage agreement within +/- 0.5 points
Distinguishes between automated evaluation, human-labelled evaluation, and LLM-judge evaluation.
"""
import logging
from typing import Any, Dict, List, Optional

import numpy as np
from scipy.stats import pearsonr, spearmanr

logger = logging.getLogger(__name__)


def compute_human_judge_agreement(
    judge_scores: List[float],
    human_scores: List[float],
) -> Dict[str, Any]:
    """
    Computes statistical agreement metrics between human annotator scores and LLM Judge scores.
    Requires at least 3 data points.
    """
    if len(judge_scores) != len(human_scores):
        raise ValueError(f"Mismatched sample counts: judge={len(judge_scores)}, human={len(human_scores)}")

    if len(judge_scores) < 3:
        return {
            "status": "insufficient_data",
            "message": "At least 3 human evaluation samples are required to compute agreement statistics.",
        }

    j_arr = np.array(judge_scores, dtype=float)
    h_arr = np.array(human_scores, dtype=float)

    # Pearson linear correlation
    r, p_val_r = pearsonr(j_arr, h_arr)

    # Spearman monotonic rank correlation
    rho, p_val_rho = spearmanr(j_arr, h_arr)

    # Mean Absolute Error
    mae = float(np.mean(np.abs(j_arr - h_arr)))

    # Percentage agreement within tolerance (e.g. within 0.5 on a 1-5 scale)
    pct_within_half = float(np.mean(np.abs(j_arr - h_arr) <= 0.50) * 100.0)
    pct_within_one = float(np.mean(np.abs(j_arr - h_arr) <= 1.00) * 100.0)

    return {
        "sample_count": len(judge_scores),
        "pearson_r": round(float(r), 4),
        "pearson_p_value": round(float(p_val_r), 6),
        "spearman_rho": round(float(rho), 4),
        "spearman_p_value": round(float(p_val_rho), 6),
        "mean_absolute_error": round(mae, 4),
        "percentage_agreement_within_0_5": round(pct_within_half, 2),
        "percentage_agreement_within_1_0": round(pct_within_one, 2),
    }


def format_agreement_report(agreement_results: Dict[str, Any]) -> str:
    """
    Generates a readable Markdown summary of agreement statistics.
    """
    if agreement_results.get("status") == "insufficient_data":
        return "Human vs. Judge Agreement: Insufficient data points to calculate correlation."

    return (
        f"### Human vs. LLM-as-Judge Agreement Summary (N={agreement_results['sample_count']})\n\n"
        f"- **Pearson Correlation (r)**: `{agreement_results['pearson_r']:.4f}` (p = {agreement_results['pearson_p_value']})\n"
        f"- **Spearman Rank Correlation (rho)**: `{agreement_results['spearman_rho']:.4f}` (p = {agreement_results['spearman_p_value']})\n"
        f"- **Mean Absolute Error (MAE)**: `{agreement_results['mean_absolute_error']:.4f}` / 5.0\n"
        f"- **Percentage Agreement (within ±0.5 points)**: `{agreement_results['percentage_agreement_within_0_5']:.1f}%`\n"
        f"- **Percentage Agreement (within ±1.0 point)**: `{agreement_results['percentage_agreement_within_1_0']:.1f}%`\n"
    )
