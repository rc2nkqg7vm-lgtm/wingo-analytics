"""High-level diagnostic summaries for the evaluation engine.

Aggregates results from holdout evaluation, stability analysis,
and statistical testing into structured diagnostic reports.
"""
from __future__ import annotations

import math
from typing import Any

import pandas as pd


def _as_dict(val: Any) -> dict[str, Any]:
    return val if isinstance(val, dict) else {}


def compile_diagnostic_report(
    quality: dict[str, Any],
    analysis: dict[str, Any],
    holdout_results: dict[str, Any] | None = None,
    stability_results: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compile a comprehensive diagnostic report."""
    q = _as_dict(quality)
    a = _as_dict(analysis)
    num_t = _as_dict(a.get("number_test"))
    bs_t = _as_dict(a.get("big_small_test"))
    col_t = _as_dict(a.get("colour_test"))
    runs_t = _as_dict(a.get("runs_test"))
    trans_t = _as_dict(a.get("transition_test"))
    temp_t = _as_dict(a.get("temporal_test"))

    rows_up = q.get("rows_uploaded")
    rows_use = q.get("rows_usable")
    report: dict[str, Any] = {
        "data_quality": {
            "rows_uploaded": rows_up,
            "rows_usable": rows_use,
            "rows_excluded": q.get("rows_excluded"),
            "duplicate_periods_count": q.get("duplicate_periods_count", 0),
            "conflicting_duplicates_count": q.get("conflicting_duplicates_count", 0),
            "missing_periods_count": q.get("missing_periods_count", 0),
            "contiguous_segments": q.get("contiguous_segments", 1),
            "quality_score": (
                q["quality_score"]
                if q.get("quality_score") is not None
                else (
                    round(rows_use / rows_up * 100.0, 2)
                    if (rows_up is not None and rows_up > 0 and rows_use is not None)
                    else None
                )
            ),
            "sort_method": q.get("sort_method"),
        },
        "uniformity_tests": {
            "digit_chi_square": {
                "statistic": num_t.get("statistic"),
                "p_value": num_t.get("p_value"),
                "cohens_w": num_t.get("cohens_w"),
                "cochran_adequate": num_t.get("cochran_adequate"),
                "interpretation": _interpret_p(num_t.get("p_value")),
            },
            "big_small_binomial": {
                "p_value": bs_t.get("p_value"),
                "effect_diff": bs_t.get("effect_diff"),
                "interpretation": _interpret_p(bs_t.get("p_value")),
            },
            "colour_joint_chi_square": {
                "statistic": col_t.get("statistic"),
                "p_value": col_t.get("p_value"),
                "cohens_w": col_t.get("cohens_w"),
                "interpretation": _interpret_p(col_t.get("p_value")),
            },
        },
        "independence_tests": {
            "runs_test": {
                "z_score": runs_t.get("z_score"),
                "p_value": runs_t.get("p_value"),
                "contiguous_segments": runs_t.get("contiguous_segments"),
                "interpretation": _interpret_p(runs_t.get("p_value")),
            },
            "transition_independence": {
                "p_value": trans_t.get("p_value"),
                "p_value_permutation": trans_t.get("p_value_permutation"),
                "cramers_v": trans_t.get("cramers_v"),
                "cochran_adequate": trans_t.get("cochran_adequate"),
                "interpretation": _interpret_p(
                    trans_t.get("p_value_permutation")
                    if trans_t.get("p_value_permutation") is not None
                    else trans_t.get("p_value")
                ),
            },
            "temporal_homogeneity": {
                "p_value": temp_t.get("p_value"),
                "cramers_v": temp_t.get("cramers_v"),
                "interpretation": _interpret_p(temp_t.get("p_value")),
            },
        },
        "multiple_testing": _as_dict(a.get("multiple_testing")),
        "disclaimers": [
            "All results are retrospective. No finding predicts future outcomes.",
            "P-values measure compatibility with a null hypothesis, not the probability that the null is true.",
            "Multiple tests increase the chance of false discoveries; consult Holm-Bonferroni (FWER) and BH (FDR) adjusted p-values.",
            "Colour and Big/Small are deterministic transformations of the number and do not provide independent evidence.",
        ],
    }

    if holdout_results is not None:
        report["holdout_evaluation"] = holdout_results

    if stability_results is not None:
        report["stability"] = stability_results

    return report


def _interpret_p(p_value: float | None) -> str:
    """Provide a cautious verbal interpretation of a p-value."""
    if p_value is None:
        return "Test not available."
    try:
        p = float(p_value)
    except (TypeError, ValueError):
        return "Test not available."
    if not math.isfinite(p):
        return "Test not available."
    if p > 0.10:
        return "No evidence against the null hypothesis at conventional levels."
    if p > 0.05:
        return "Weak evidence against the null; would not reject at α = 0.05."
    if p > 0.01:
        return (
            "Moderate evidence against the null at α = 0.05. "
            "Consider multiple-testing context and sample size."
        )
    return (
        "Strong evidence against the null at conventional levels. "
        "Verify with independent data before drawing conclusions."
    )


def sensitivity_summary(
    df: pd.DataFrame, analysis_fn, fractions: list[float] | None = None
) -> pd.DataFrame:
    """Run the analysis on different data fractions to check sensitivity."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["fraction", "n_records", "chi2_p_value"])
    if fractions is None:
        fractions = [0.25, 0.50, 0.75, 1.0]

    results = []
    for frac in sorted(fractions):
        n = max(1, int(len(df) * frac))
        subset = df.iloc[:n]
        try:
            result = analysis_fn(subset) or {}
            p_val = (result.get("number_test") or {}).get("p_value") if isinstance(result, dict) else None
        except Exception:
            p_val = None
        results.append(
            {"fraction": frac, "n_records": n, "chi2_p_value": p_val}
        )

    return pd.DataFrame(results)
