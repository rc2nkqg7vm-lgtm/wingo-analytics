"""Temporal analytics — segment distribution, rolling entropy, and CUSUM.

Disclaimer: All statistics are purely descriptive summaries of historical data.
They do not predict future outcomes and should never be used as betting advice.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from core.analysis import temporal_stability


def segment_distribution(
    frame: pd.DataFrame, chunks: int = 5
) -> pd.DataFrame:
    """Split records into chronological segments and tabulate digit shares."""
    return temporal_stability(frame, chunks=chunks)


def rolling_entropy(
    frame: pd.DataFrame, window: int = 30
) -> pd.DataFrame:
    """Compute Shannon entropy (bits) over a sliding window of *window* draws.

    Returns a DataFrame with columns ``start_index`` and ``entropy``.
    """
    if frame is None or frame.empty or "number" not in frame.columns or int(window) <= 0:
        return pd.DataFrame(columns=["start_index", "entropy"])
    num_s = pd.to_numeric(frame["number"], errors="coerce")
    valid = num_s[(num_s.notna()) & (num_s % 1 == 0) & num_s.between(0, 9)].astype(int).to_numpy()
    n = len(valid)
    if n < window:
        return pd.DataFrame(columns=["start_index", "entropy"])

    rows: list[dict[str, Any]] = []
    for i in range(n - window + 1):
        chunk = valid[i : i + window]
        counts = np.bincount(chunk, minlength=10).astype(float)
        probs = counts / window
        probs = probs[probs > 0]
        ent = float(-np.sum(probs * np.log2(probs)))
        rows.append({"start_index": i, "entropy": ent})
    return pd.DataFrame(rows)


def rolling_big_small_ratio(
    frame: pd.DataFrame, window: int = 50
) -> pd.DataFrame:
    """Compute the rolling proportion of 'Big' outcomes over a sliding window in O(N)."""
    if "big_small" not in frame.columns or frame.empty:
        return pd.DataFrame(columns=["start_index", "big_share", "window_size"])

    bs_series = (frame["big_small"] == "Big").astype(np.float64).to_numpy()
    n = len(bs_series)
    if n < window or window <= 0:
        return pd.DataFrame(columns=["start_index", "big_share", "window_size"])

    csum = np.insert(np.cumsum(bs_series), 0, 0.0)
    shares = (csum[window:] - csum[:-window]) / float(window)
    return pd.DataFrame({
        "start_index": np.arange(len(shares), dtype=np.int32),
        "big_share": shares,
        "window_size": np.full(len(shares), window, dtype=np.int32),
    })


def cusum_analysis(frame: pd.DataFrame) -> pd.DataFrame:
    """Vectorized Cumulative sum (CUSUM) chart for each digit 0..9.

    Uses compact NumPy ``int32`` / ``int8`` / ``float32`` arrays instead of millions
    of Python dicts, bounding heap footprint well below 20 MiB at N = 100,000.
    """
    if frame is None or frame.empty or "number" not in frame.columns:
        return pd.DataFrame(columns=["position", "digit", "cusum"])

    num_s = pd.to_numeric(frame["number"], errors="coerce")
    numbers = num_s[(num_s.notna()) & (num_s % 1 == 0) & num_s.between(0, 9)].astype(np.int16).to_numpy()
    n = len(numbers)
    if n == 0:
        return pd.DataFrame(columns=["position", "digit", "cusum"])

    positions = np.tile(np.arange(n, dtype=np.int32), 10)
    digits_col = np.repeat(np.arange(10, dtype=np.int8), n)
    cusum_chunks = [
        np.cumsum((numbers == d).astype(np.float32) - np.float32(0.1), dtype=np.float32)
        for d in range(10)
    ]
    return pd.DataFrame({
        "position": positions,
        "digit": digits_col,
        "cusum": np.concatenate(cusum_chunks),
    })


def change_point_detection(
    frame: pd.DataFrame,
    min_segment: int = 30,
    n_perm: int = 250,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Multiplicity-calibrated single shift-point scan (max-t with permutation calibration).

    Scans candidate split indices [min_segment, n - min_segment] and controls global
    family-wise Type-I error via permutation calibration of the maximum standardized
    mean-difference statistic (eliminating naive multiple-look inflation).
    """
    if frame is None or frame.empty or "number" not in frame.columns:
        return []

    clean_frame = frame.dropna(subset=["number"]).reset_index(drop=True)
    vals = clean_frame["number"].astype(float).values
    n = len(vals)
    if n < 2 * min_segment:
        return []

    def _max_split_t(arr: np.ndarray) -> tuple[float, int | None]:
        csum = np.cumsum(arr)
        csum2 = np.cumsum(arr * arr)
        total_s = csum[-1]
        total_s2 = csum2[-1]
        k_idx = np.arange(min_segment, len(arr) - min_segment + 1)
        n1 = k_idx.astype(float)
        n2 = (len(arr) - k_idx).astype(float)
        s1 = csum[k_idx - 1]
        s2 = total_s - s1
        m1 = s1 / n1
        m2 = s2 / n2
        ss1 = csum2[k_idx - 1] - (s1 * s1) / n1
        ss2 = (total_s2 - csum2[k_idx - 1]) - (s2 * s2) / n2
        v1 = np.maximum(0.0, ss1 / np.maximum(1.0, n1 - 1.0))
        v2 = np.maximum(0.0, ss2 / np.maximum(1.0, n2 - 1.0))
        se = np.sqrt(np.maximum(1e-12, v1 / n1 + v2 / n2))
        t_abs = np.abs(m1 - m2) / se
        pos = int(np.argmax(t_abs))
        return float(t_abs[pos]), int(k_idx[pos])

    obs_max_t, best_idx = _max_split_t(vals)
    if best_idx is None:
        return []

    s1 = vals[:best_idx]
    s2 = vals[best_idx:]
    _, raw_p = stats.ttest_ind(s1, s2, equal_var=False)

    # Permutation calibration of max_k |t(k)| under global i.i.d. exchangeability
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(n_perm):
        perm_t, _ = _max_split_t(rng.permutation(vals))
        if perm_t >= obs_max_t - 1e-12:
            exceed += 1
    perm_p = float((exceed + 1) / (n_perm + 1))

    if perm_p < 0.05:
        return [{
            "change_point_index": best_idx,
            "period": str(clean_frame.iloc[best_idx].get("period", f"Index {best_idx}")),
            "p_value": float(perm_p),
            "raw_min_p_value": float(raw_p),
            "max_t_statistic": round(obs_max_t, 4),
            "mean_before": float(s1.mean()),
            "mean_after": float(s2.mean()),
            "note": "Permutation-calibrated max-|t| changepoint scan (FWER controlled across all split points).",
        }]

    return []
