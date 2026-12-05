"""Plain-language retrospective research narratives for WinGo Analytics."""

from __future__ import annotations

import math
from typing import Any


def _fmt(val: Any, decimals: int = 4) -> str:
    if val is None:
        return "—"
    try:
        f = float(val)
        if not math.isfinite(f):
            return "—"
        return f"{f:.{decimals}f}"
    except (TypeError, ValueError):
        return str(val)


def _format_p_narrative(p_value: Any, alpha: float = 0.05) -> str:
    if p_value is None:
        return "insufficient sample size for inference"
    try:
        p = float(p_value)
    except (TypeError, ValueError):
        return "unavailable"
    if not math.isfinite(p):
        return "unavailable"
    if p < alpha:
        return f"statistically significant deviation from the null hypothesis (p = {p:.4f} < alpha = {alpha})"
    return f"no statistically significant departure from the null hypothesis (p = {p:.4f} >= alpha = {alpha})"


def generate_statistical_narrative(
    analysis: dict[str, Any],
    quality: dict[str, Any],
    alpha: float = 0.05,
) -> dict[str, str]:
    """Generate structured, non-predictive retrospective narrative findings."""
    n_rows = int(quality.get("rows_usable", 0) or 0)
    n_uploaded = int(quality.get("rows_uploaded", n_rows) or 0)
    dup_count = int(quality.get("duplicate_periods_count", 0) or 0)
    conflict_count = int(quality.get("conflicting_duplicates_count", 0) or 0)
    missing_count = int(quality.get("missing_periods_count", 0) or 0)
    mismatch_count = int(quality.get("big_small_mismatches_count", 0) or 0)
    n_segments = int(quality.get("contiguous_segments", 1) or 1)
    dq_score = quality.get("quality_score", 0.0)

    num_test = analysis.get("number_test") or {}
    bs_test = analysis.get("big_small_test") or {}
    col_test = analysis.get("colour_test") or {}
    runs = analysis.get("runs_test") or {}
    trans = analysis.get("transition_test") or {}
    temp_test = analysis.get("temporal_test") or {}
    entropy_info = analysis.get("entropy_analysis") or {}
    mt_info = analysis.get("multiple_testing") or {}

    # 1. Executive Summary
    any_fdr = bool(mt_info.get("any_fdr_significant", False))
    mt_count = int(mt_info.get("n_tests", 0) or 0)
    if n_rows == 0:
        exec_sum = "No validated records are available in the selected scope for statistical evaluation."
    elif any_fdr:
        exec_sum = (
            f"Across N = {n_rows:,} validated rounds ({n_segments} contiguous segment(s)), "
            f"at least one confirmatory test in the {mt_count}-test family survived Benjamini-Hochberg FDR "
            f"correction (alpha = {alpha}). Inspect effect sizes and segment stationarity carefully; "
            "retrospective deviations do not imply forward predictability."
        )
    else:
        exec_sum = (
            f"Across N = {n_rows:,} validated rounds ({n_segments} contiguous segment(s)), "
            f"no confirmatory diagnostic rejected the memoryless uniform null after Benjamini-Hochberg FDR "
            f"correction across {mt_count} primary hypotheses (alpha = {alpha}). Observed fluctuations remain "
            "compatible with finite-sample random variance."
        )

    # 2. Data Integrity
    data_integrity = (
        f"Uploaded/inspected {n_uploaded:,} rows; {n_rows:,} usable ({dq_score}% quality score, "
        f"sorted via {quality.get('sort_method', 'unknown')}). "
        f"Audit counters: {dup_count} duplicate period(s) ({conflict_count} value conflict(s)), "
        f"{missing_count} missing period ID(s) across outage gaps forming {n_segments} contiguous segment(s), "
        f"and {mismatch_count} Big/Small rule mismatch(es)."
    )

    # 3. Uniformity & Entropy
    chi_val = _fmt(num_test.get("statistic"), 3)
    chi_p = num_test.get("p_value")
    w_eff = _fmt(num_test.get("cohens_w"), 4)
    obs_h = _fmt(entropy_info.get("observed_entropy"), 4)
    max_h = _fmt(entropy_info.get("theoretical_maximum", 3.3219), 4)
    cochran_note = "" if num_test.get("cochran_adequate", True) else " (Caution: sample below Cochran N >= 50 rule.)"
    uniformity = (
        f"Digit uniformity chi-square(df=9) = {chi_val} ({_format_p_narrative(chi_p, alpha)}; Cohen's w = {w_eff}). "
        f"Joint 4-state colour partition chi-square(df=3) = {_fmt(col_test.get('statistic'), 3)} "
        f"({_format_p_narrative(col_test.get('p_value'), alpha)}). "
        f"Observed discrete Shannon entropy H = {obs_h} bits vs. theoretical maximum log2(10) = {max_h} bits.{cochran_note}"
    )

    # 4. Binary Balance
    big_share = bs_test.get("big_share")
    big_p = bs_test.get("p_value")
    ci_low = _fmt(bs_test.get("ci95_low"), 4)
    ci_high = _fmt(bs_test.get("ci95_high"), 4)
    share_str = f"{float(big_share):.2%}" if big_share is not None else "—"
    binary_balance = (
        f"Big outcome share (digits 5-9): {share_str} (95% Wilson CI: [{ci_low}, {ci_high}]; "
        f"{bs_test.get('big_count', 0):,} Big vs. {bs_test.get('small_count', 0):,} Small). "
        f"Two-sided exact binomial test vs. p=0.50: {_format_p_narrative(big_p, alpha)}."
    )

    # 5. Serial Independence (contiguity-aware)
    runs_z = _fmt(runs.get("z_score"), 3)
    runs_p = runs.get("p_value")
    n_trans = trans.get("transitions", 0)
    trans_p_perm = trans.get("p_value_permutation")
    trans_p = trans_p_perm if trans_p_perm is not None else trans.get("p_value")
    cramers_v = _fmt(trans.get("cramers_v"), 4)
    independence = (
        f"Contiguity-aware pooled Wald-Wolfowitz runs test: Z = {runs_z} across "
        f"{runs.get('contiguous_segments', n_segments)} contiguous segment(s) ({_format_p_narrative(runs_p, alpha)}). "
        f"First-order digit transition matrix ({n_trans:,} contiguous transitions): Cramer's V = {cramers_v}, "
        f"{_format_p_narrative(trans_p, alpha)}."
    )

    # 6. Temporal Stability
    temp_p = temp_test.get("p_value")
    temp_v = _fmt(temp_test.get("cramers_v"), 4)
    temporal_findings = (
        f"Chronological segment homogeneity test across {temp_test.get('chunks', 5)} epoch chunks: "
        f"chi-square = {_fmt(temp_test.get('statistic'), 3)}, Cramer's V = {temp_v} "
        f"({_format_p_narrative(temp_p, alpha)})."
    )

    # 7. Academic Limitations
    limitations = (
        "Methodological Limitations: (1) Big/Small and Colour outcomes are deterministic functions of the primary 0-9 digit "
        "and are correlated rather than independent evidence streams; (2) outage gaps and channel transitions break strict seriality "
        "and reduce effective contiguous transition counts; (3) exploratory hypothesis scans inflate false discoveries unless bounded by "
        "Holm-Bonferroni or Benjamini-Hochberg adjustments; (4) this platform performs retrospective statistical evaluation only and "
        "neither forecasts future draws nor provides actionable wagering guidance."
    )

    return {
        "executive_summary": exec_sum,
        "data_integrity": data_integrity,
        "uniformity_findings": uniformity,
        "binary_balance_findings": binary_balance,
        "independence_findings": independence,
        "temporal_stability_findings": temporal_findings,
        "academic_limitations": limitations,
    }
