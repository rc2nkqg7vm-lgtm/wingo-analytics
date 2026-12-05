"""Wald's Sequential Probability Ratio Test (SPRT) for symmetric anomaly monitoring.

Uses an exact two-sided symmetric mixture likelihood ratio over H1+ (p0 + delta) and
H1- (p0 - delta), strictly partitioned along contiguous segments via ``split_contiguous_blocks``.
All statistics are descriptive summaries of historical records.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from core.temporal import split_contiguous_blocks


def wald_sprt_test(
    df: pd.DataFrame,
    metric: str = "big_small",
    p0: float = 0.50,
    p1: float = 0.55,
    alpha: float = 0.01,
    beta: float = 0.01,
) -> dict[str, Any] | None:
    """Run two-sided symmetric mixture SPRT detecting both upward (p0 + d) and downward (p0 - d) shifts."""
    if df is None or not isinstance(df, pd.DataFrame) or len(df) < 10:
        return None

    blocks = split_contiguous_blocks(df, min_len=1)
    seg_arrays: list[np.ndarray] = []
    for seg in blocks:
        if metric == "big_small" and "big_small" in seg.columns:
            arr = (seg["big_small"].dropna().astype(str).str.strip().str.lower() == "big").astype(int).to_numpy()
        elif "number" in seg.columns:
            arr = (seg["number"].dropna().astype(int).to_numpy() % 2 == 1).astype(int)
        else:
            continue
        if len(arr) > 0:
            seg_arrays.append(arr)

    if not seg_arrays:
        return None

    x = np.concatenate(seg_arrays)
    n = int(len(x))
    if n < 10:
        return None

    delta = max(1e-4, abs(float(p1) - float(p0)))
    p_hi = min(0.9999, float(p0) + delta)
    p_lo = max(0.0001, float(p0) - delta)

    upper_a = math.log((1.0 - beta) / alpha)
    lower_b = math.log(beta / (1.0 - alpha))

    s1_hi = math.log(p_hi / p0)
    s0_hi = math.log((1.0 - p_hi) / (1.0 - p0))
    s1_lo = math.log(p_lo / p0)
    s0_lo = math.log((1.0 - p_lo) / (1.0 - p0))

    inc_hi = np.where(x == 1, s1_hi, s0_hi)
    inc_lo = np.where(x == 1, s1_lo, s0_lo)
    llr_hi = np.cumsum(inc_hi)
    llr_lo = np.cumsum(inc_lo)

    # Exact symmetric two-point mixture log-likelihood ratio: ln(0.5*exp(llr_hi) + 0.5*exp(llr_lo))
    mix_llr = np.logaddexp(llr_hi, llr_lo) - math.log(2.0)
    current_val = float(mix_llr[-1])

    upper_hits = np.where(mix_llr >= upper_a)[0]
    lower_hits = np.where(mix_llr <= lower_b)[0]
    first_u = int(upper_hits[0]) if upper_hits.size > 0 else None
    first_l = int(lower_hits[0]) if lower_hits.size > 0 else None

    if first_u is not None and (first_l is None or first_u <= first_l):
        direction = "upward" if llr_hi[first_u] >= llr_lo[first_u] else "downward"
        decision = f"Reject H0 ({direction} shift crossed upper boundary at observation #{first_u + 1})"
    elif first_l is not None and (first_u is None or first_l < first_u):
        decision = f"Accept H0 (Crossed lower boundary at observation #{first_l + 1})"
    else:
        decision = "Indeterminate / Continue Sampling (Trajectory inside acceptance boundaries)"

    return {
        "n": n,
        "metric": metric,
        "p0": p0,
        "p1": p1,
        "p_low": round(p_lo, 4),
        "p_high": round(p_hi, 4),
        "alpha": alpha,
        "beta": beta,
        "contiguous_segments": len(seg_arrays),
        "upper_boundary": round(float(upper_a), 4),
        "lower_boundary": round(float(lower_b), 4),
        "current_llr": round(current_val, 4),
        "decision": decision,
        "trajectory": [round(float(v), 4) for v in mix_llr],
        "interpretation": (
            f"Two-sided mixture SPRT LLR = {current_val:.4f} across {n} observations "
            f"(Boundaries: [{lower_b:.2f}, {upper_a:.2f}], {len(seg_arrays)} segment(s)). Status: {decision}."
        ),
    }
