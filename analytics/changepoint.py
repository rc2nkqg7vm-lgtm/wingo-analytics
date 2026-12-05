"""Bayesian Online Change-Point Detection (BOCPD) and segmentation for WinGo 30S.

Implements the Adams & MacKay (2007) algorithm to compute the recursive posterior
distribution over run lengths (time since last structural regime change) and identify
potential shifts in the outcome distribution.

Disclaimer: All statistics are descriptive summaries of historical records.
They do not predict future outcomes and must not be used as betting advice.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from core.temporal import split_contiguous_blocks


def _validate_df(df: pd.DataFrame | None, min_rows: int = 30) -> bool:
    """Return True if df is valid and has at least min_rows."""
    if df is None or not isinstance(df, pd.DataFrame):
        return False
    if "number" not in df.columns:
        return False
    return len(df) >= min_rows


def bayesian_online_changepoint_detection(
    df: pd.DataFrame,
    hazard_rate: float = 1.0 / 200.0,
    metric: str = "big_small",
    alpha0: float = 1.0,
    beta0: float = 1.0,
) -> dict[str, Any] | None:
    """Run Adams & MacKay Bayesian Online Changepoint Detection (BOCPD).

    Parameters
    ----------
    df : pd.DataFrame
        Data containing 'big_small' or 'number'.
    hazard_rate : float
        Prior probability of a changepoint per draw (default 1/200).
    metric : str
        'big_small' (Big=1, Small=0) or 'parity' (Odd=1, Even=0).
    alpha0, beta0 : float
        Prior hyperparameters for the Beta conjugate likelihood.

    Returns
    -------
    dict with:
    - n: int
    - changepoint_probabilities: list of float (P(r_t = 0) at each draw)
    - detected_changepoints: list of dict (indices, period, probability)
    - max_run_lengths: list of int (MAP run length at each step)
    - interpretation: str
    """
    if not _validate_df(df, min_rows=30):
        return None

    if metric == "big_small" and "big_small" in df.columns:
        clean = df.loc[df["big_small"].notna()].reset_index(drop=True)
        x = (clean["big_small"] == "Big").astype(int).values
    else:
        clean = df.loc[df["number"].notna()].reset_index(drop=True)
        x = (clean["number"] % 2 == 1).astype(int).values

    periods = clean["period"].astype(str).tolist() if "period" in clean.columns else [str(i) for i in range(len(x))]
    n = len(x)
    if n < 30:
        return None

    # Initialize at t=0 with explicit run-length vector so pruning never shifts run-length indices
    r_dist = np.array([1.0])
    run_lengths = np.array([0], dtype=np.int64)
    alpha_params = np.array([alpha0])
    beta_params = np.array([beta0])

    h = hazard_rate
    cp_probs: list[float] = [float(h)]
    map_run_lengths: list[int] = [0]

    for t in range(n):
        val = x[t]
        prior_pred = (alpha0 / (alpha0 + beta0)) if val == 1 else (beta0 / (alpha0 + beta0))
        total_param = alpha_params + beta_params
        growth_pred = (alpha_params / total_param) if val == 1 else (beta_params / total_param)

        growth_prob = r_dist * growth_pred * (1.0 - h)
        cp_prob = prior_pred * h * float(np.sum(r_dist))

        new_r_dist = np.empty(len(growth_prob) + 1)
        new_r_dist[0] = cp_prob
        new_r_dist[1:] = growth_prob

        new_run_lengths = np.empty(len(run_lengths) + 1, dtype=np.int64)
        new_run_lengths[0] = 0
        new_run_lengths[1:] = run_lengths + 1

        sum_p = np.sum(new_r_dist)
        if sum_p > 0:
            new_r_dist /= sum_p
        else:
            new_r_dist = np.zeros(len(new_r_dist))
            new_r_dist[0] = 1.0

        new_alpha = np.empty(len(alpha_params) + 1)
        new_alpha[0] = alpha0 + val
        new_alpha[1:] = alpha_params + val

        new_beta = np.empty(len(beta_params) + 1)
        new_beta[0] = beta0 + (1 - val)
        new_beta[1:] = beta_params + (1 - val)

        # Prune negligible probabilities (< 1e-4), always preserving r_t = 0 changepoint slot
        cutoff = 1e-4
        mask = new_r_dist >= cutoff
        mask[0] = True
        new_r_dist = new_r_dist[mask]
        run_lengths = new_run_lengths[mask]
        new_alpha = new_alpha[mask]
        new_beta = new_beta[mask]
        new_r_dist /= np.sum(new_r_dist)

        r_dist = new_r_dist
        alpha_params = new_alpha
        beta_params = new_beta

        cp_probs.append(float(r_dist[0]))
        map_run_lengths.append(int(run_lengths[int(np.argmax(r_dist))]))

    # Identify changepoints via BOTH instantaneous P(r_t = 0) peaks AND validated MAP run-length resets
    detected: list[dict[str, Any]] = []
    prob_slice = cp_probs[1:]
    rl_slice = map_run_lengths[1:]

    # Track confirmed shift locations via MAP run-length drop + two-proportion z confirmation
    last_cp_idx = -20
    for idx in range(20, len(rl_slice)):
        prev_rl = rl_slice[idx - 1]
        curr_rl = rl_slice[idx]
        if prev_rl - curr_rl >= 15 and 3 <= curr_rl <= idx // 2:
            cp_idx = idx - curr_rl
            if cp_idx - last_cp_idx >= 25 and cp_idx >= 20 and (n - cp_idx) >= 20:
                seg_before = x[max(0, cp_idx - 100):cp_idx]
                seg_after = x[cp_idx:min(n, cp_idx + 100)]
                p1, p2 = float(np.mean(seg_before)), float(np.mean(seg_after))
                n1, n2 = len(seg_before), len(seg_after)
                pooled = (np.sum(seg_before) + np.sum(seg_after)) / (n1 + n2)
                se = math.sqrt(max(1e-12, pooled * (1.0 - pooled) * (1.0 / n1 + 1.0 / n2)))
                z_stat = abs(p1 - p2) / se
                if z_stat >= 2.8:  # Bonferroni-adjusted shift confirmation (p < ~0.005)
                    detected.append({
                        "index": int(cp_idx),
                        "period": periods[cp_idx] if cp_idx < len(periods) else str(cp_idx),
                        "probability": round(max(float(prob_slice[cp_idx]), min(0.99, 1.0 - math.exp(-0.5 * z_stat * z_stat))), 4),
                        "z_confirmation": round(float(z_stat), 3),
                        "method": "map_runlength_reset",
                    })
                    last_cp_idx = cp_idx

    for idx, p_val in enumerate(prob_slice):
        if p_val >= 0.15:
            left = prob_slice[idx - 1] if idx > 0 else 0.0
            right = prob_slice[idx + 1] if idx < len(prob_slice) - 1 else 0.0
            if p_val >= left and p_val >= right and all(abs(d["index"] - idx) > 15 for d in detected):
                detected.append({
                    "index": int(idx),
                    "period": periods[idx] if idx < len(periods) else str(idx),
                    "probability": round(float(p_val), 4),
                    "method": "instantaneous_cp_peak",
                })

    detected.sort(key=lambda d: d["index"])

    return {
        "n": n,
        "hazard_rate": hazard_rate,
        "metric": metric,
        "changepoint_probabilities": [round(float(p), 4) for p in prob_slice],
        "map_run_lengths": rl_slice,
        "detected_changepoints": detected,
        "num_regimes_detected": len(detected),
        "interpretation": (
            f"BOCPD evaluated across {n} rounds. No validated regime resets detected "
            "(P(cp) >= 0.15 or confirmed MAP run-length drop); steady run-length growth supports stability."
            if not detected
            else f"BOCPD detected {len(detected)} candidate regime shift point(s) in the sequence."
        ),
    }


def pelt_segmentation(
    df: pd.DataFrame,
    penalty_factor: float = 3.0,
    metric: str = "number",
) -> dict[str, Any] | None:
    """Perform optimal offline segmentation with penalty for number of change-points.

    Uses dynamic programming with pruning (PELT) under a Gaussian mean-shift model.
    """
    if not _validate_df(df, min_rows=40):
        return None

    if metric == "number":
        clean = df.loc[df["number"].notna()].reset_index(drop=True)
        x = clean["number"].values.astype(float)
    elif "big_small" in df.columns:
        clean = df.loc[df["big_small"].notna()].reset_index(drop=True)
        x = (clean["big_small"] == "Big").astype(float).values
    else:
        clean = df.loc[df["number"].notna()].reset_index(drop=True)
        x = (clean["number"] >= 5).astype(float).values

    n = len(x)
    if n < 40:
        return None

    contiguous_segments = len(split_contiguous_blocks(clean, min_len=1))
    periods = clean["period"].astype(str).tolist() if "period" in clean.columns else [str(i) for i in range(n)]

    # Penalty beta = penalty_factor * sigma^2 * log(n) (Killick et al. 2012 Gaussian-mean BIC)
    sigma2 = float(np.var(x, ddof=1)) if n > 1 else 1.0
    sigma2 = max(sigma2, 1e-6)
    beta = penalty_factor * sigma2 * math.log(max(2, n))

    # Prefix sums for O(1) vectorized quadratic SSE segment cost evaluation
    prefix_sum = np.insert(np.cumsum(x), 0, 0.0)
    prefix_sum_sq = np.insert(np.cumsum(x ** 2), 0, 0.0)

    # F[t] = optimal cost for prefix x[0:t]; F[1..min_size-1] MUST be +inf to prevent sub-min_size segments
    min_size = 5
    f_cost = np.full(n + 1, np.inf, dtype=float)
    f_cost[0] = -beta
    admissible: list[int] = [0]
    tau_prev = [0] * (n + 1)

    for t in range(min_size, n + 1):
        if t >= 2 * min_size:
            admissible.append(t - min_size)

        cands_arr = np.asarray(admissible, dtype=np.int64)
        counts = t - cands_arr
        sm = prefix_sum[t] - prefix_sum[cands_arr]
        sm_sq = prefix_sum_sq[t] - prefix_sum_sq[cands_arr]
        seg_costs = np.maximum(0.0, sm_sq - (sm * sm) / counts)
        total_costs = f_cost[cands_arr] + seg_costs + beta

        best_pos = int(np.argmin(total_costs))
        best_cost = float(total_costs[best_pos])
        f_cost[t] = best_cost
        tau_prev[t] = int(cands_arr[best_pos])

        # Exact PELT pruning theorem (K = 0 for Gaussian mean SSE): drop s when f(s) + C(s, t) > f(t)
        keep_mask = (f_cost[cands_arr] + seg_costs) <= best_cost + 1e-12
        admissible = cands_arr[keep_mask].tolist()

    # Traceback changepoints
    cps: list[int] = []
    curr = n
    while curr > 0:
        prev = tau_prev[curr]
        if prev > 0:
            cps.append(prev)
        curr = prev
    cps.reverse()

    segments: list[dict[str, Any]] = []
    bounds = [0] + cps + [n]
    for i in range(len(bounds) - 1):
        s_idx, e_idx = bounds[i], bounds[i + 1]
        seg_vals = x[s_idx:e_idx]
        segments.append({
            "segment_id": i + 1,
            "start_index": s_idx,
            "end_index": e_idx - 1,
            "start_period": periods[s_idx] if s_idx < len(periods) else str(s_idx),
            "end_period": periods[e_idx - 1] if e_idx - 1 < len(periods) else str(e_idx - 1),
            "count": len(seg_vals),
            "mean": round(float(np.mean(seg_vals)), 4),
            "std": round(float(np.std(seg_vals, ddof=1) if len(seg_vals) > 1 else 0.0), 4),
        })

    return {
        "n": n,
        "contiguous_segments": contiguous_segments,
        "penalty_beta": round(float(beta), 4),
        "changepoints": cps,
        "num_segments": len(segments),
        "segments": segments,
        "interpretation": (
            f"PELT segmentation partitioned series into {len(segments)} segments. "
            "Homogeneous segment means confirm stationary distribution across draws."
            if len(segments) == 1
            else f"PELT identified {len(segments)} distinct statistical segments."
        ),
    }
