"""Contiguity-aware distribution stability diagnostics.

Evaluates sliding-window uniformity and Big/Small balance strictly within contiguous
channel/sequence segments, correcting for overlapping multiplicity via BH-FDR and
reporting non-overlapping independent window summaries alongside overlapping slices.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from analytics.significance import benjamini_hochberg
from core.temporal import split_contiguous_blocks


def sliding_chi_square(
    df: pd.DataFrame, window: int = 100, step: int = 20
) -> pd.DataFrame:
    """Compute chi-square uniformity statistic across sliding windows strictly within contiguous blocks."""
    cols = ["window_start", "window_end", "segment_id", "window_size", "step", "chi2_statistic", "p_value", "p_fdr"]
    step = max(1, int(step))
    window = int(window)
    if df is None or "number" not in df.columns or df.empty or len(df) < window or window < 50:
        return pd.DataFrame(columns=cols)

    blocks = split_contiguous_blocks(df, min_len=window)
    if not blocks:
        return pd.DataFrame(columns=cols)

    results: list[dict[str, Any]] = []
    global_offset = 0

    for seg_idx, seg in enumerate(blocks, start=1):
        nums_raw = pd.to_numeric(seg["number"], errors="coerce").dropna().astype(int).to_numpy()
        numbers = nums_raw[(nums_raw >= 0) & (nums_raw <= 9)]
        n_seg = len(numbers)
        seg_id = int(seg["contig_segment_id"].iloc[0]) if "contig_segment_id" in seg.columns else seg_idx
        for start in range(0, n_seg - window + 1, step):
            end = start + window
            chunk = numbers[start:end]
            counts = np.bincount(chunk, minlength=10)[:10]
            expected = np.full(10, len(chunk) / 10.0)
            chi2_stat, p_val = stats.chisquare(counts, f_exp=expected)
            results.append(
                {
                    "window_start": global_offset + start,
                    "window_end": global_offset + end,
                    "segment_id": seg_id,
                    "window_size": window,
                    "step": step,
                    "chi2_statistic": float(chi2_stat),
                    "p_value": float(p_val),
                }
            )
        global_offset += n_seg

    if not results:
        return pd.DataFrame(columns=cols)
    out_df = pd.DataFrame(results)
    out_df["p_fdr"] = benjamini_hochberg(out_df["p_value"].tolist())
    return out_df


def sliding_big_small_balance(
    df: pd.DataFrame, window: int = 100, step: int = 20
) -> pd.DataFrame:
    """Compute Big/Small balance p-value across sliding windows strictly within contiguous blocks."""
    cols = ["window_start", "window_end", "segment_id", "big_count", "big_rate", "p_value"]
    step = max(1, int(step))
    window = max(2, int(window))
    if df is None or "big_small" not in df.columns or df.empty or len(df) < window:
        return pd.DataFrame(columns=cols)

    blocks = split_contiguous_blocks(df, min_len=window)
    results: list[dict[str, Any]] = []
    global_offset = 0

    for seg_idx, seg in enumerate(blocks, start=1):
        bs = seg["big_small"].dropna().to_numpy()
        n_seg = len(bs)
        seg_id = int(seg["contig_segment_id"].iloc[0]) if "contig_segment_id" in seg.columns else seg_idx
        for start in range(0, n_seg - window + 1, step):
            end = start + window
            chunk = bs[start:end]
            valid = [v for v in chunk if v in ("Big", "Small")]
            n_valid = len(valid)
            if n_valid < 2:
                continue
            big_count = sum(1 for v in valid if v == "Big")
            test = stats.binomtest(big_count, n=n_valid, p=0.5)
            results.append(
                {
                    "window_start": global_offset + start,
                    "window_end": global_offset + end,
                    "segment_id": seg_id,
                    "big_count": big_count,
                    "big_rate": big_count / n_valid,
                    "p_value": float(test.pvalue),
                }
            )
        global_offset += n_seg

    return pd.DataFrame(results) if results else pd.DataFrame(columns=cols)


def overall_stability_score(
    chi_sq_results: pd.DataFrame, threshold: float = 0.05
) -> dict[str, Any]:
    """Compute descriptive stability score across overlapping AND non-overlapping independent windows."""
    if chi_sq_results is None or chi_sq_results.empty or "p_value" not in chi_sq_results.columns:
        return {
            "windows_evaluated": 0,
            "windows_not_rejected": 0,
            "windows_not_rejected_fdr": 0,
            "independent_windows": 0,
            "stability_score": None,
            "stability_score_fdr": None,
            "stability_score_independent": None,
            "threshold": threshold,
            "note": "Insufficient data for stability assessment.",
        }

    n_windows = len(chi_sq_results)
    n_not_rejected = int((chi_sq_results["p_value"] > threshold).sum())
    if "p_fdr" in chi_sq_results.columns:
        n_not_rejected_fdr = int((chi_sq_results["p_fdr"] > threshold).sum())
    else:
        n_not_rejected_fdr = n_not_rejected

    # Extract greedy non-overlapping subset (window_start >= prev window_end per segment)
    indep_rows = []
    last_end_by_seg: dict[int, int] = {}
    for _, row in chi_sq_results.iterrows():
        seg_key = int(row.get("segment_id", 1))
        w_start = int(row["window_start"])
        w_end = int(row["window_end"])
        if w_start >= last_end_by_seg.get(seg_key, -1):
            indep_rows.append(row)
            last_end_by_seg[seg_key] = w_end

    n_indep = len(indep_rows)
    if n_indep > 0:
        indep_p = [float(r["p_value"]) for r in indep_rows]
        indep_fdr = benjamini_hochberg(indep_p)
        indep_pass = sum(1 for pf in indep_fdr if pf > threshold)
        stab_indep = round(indep_pass / n_indep, 4)
    else:
        stab_indep = None

    return {
        "windows_evaluated": n_windows,
        "windows_not_rejected": n_not_rejected,
        "windows_not_rejected_fdr": n_not_rejected_fdr,
        "independent_windows": n_indep,
        "stability_score": round(n_not_rejected / n_windows, 4),
        "stability_score_fdr": round(n_not_rejected_fdr / n_windows, 4),
        "stability_score_independent": stab_indep,
        "threshold": threshold,
        "note": (
            "Evaluated strictly within contiguous segments (min window >= 50 per Cochran rule). "
            "Reports raw overlapping, BH-FDR overlapping, and non-overlapping independent subsample stability."
        ),
    }
