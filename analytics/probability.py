"""Probability helpers — Wilson intervals, entropy, and Bayesian posteriors.

Disclaimer: All statistics are purely descriptive summaries of historical data.
They do not predict future outcomes and should never be used as betting advice.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def wilson_interval(
    successes: int, trials: int, alpha: float = 0.05
) -> tuple[float, float]:
    """Wilson score confidence interval for a binomial proportion.

    Returns (lower, upper). For *trials* <= 0 both bounds are NaN.
    """
    if trials <= 0:
        return (float("nan"), float("nan"))
    z = stats.norm.ppf(1 - alpha / 2)
    p = successes / trials
    den = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / den
    half = (
        z
        * math.sqrt((p * (1 - p) / trials) + (z * z / (4 * trials * trials)))
        / den
    )
    return max(0.0, center - half), min(1.0, center + half)


def entropy(probabilities: np.ndarray) -> float:
    """Shannon entropy in bits for a discrete probability vector.

    Zero-probability entries are silently ignored (0 · log₂ 0 = 0).
    """
    p = np.asarray(probabilities, dtype=float)
    p = p[p > 0]
    if len(p) == 0:
        return 0.0
    return float(-np.sum(p * np.log2(p)))


def entropy_analysis(frame: pd.DataFrame) -> dict[str, Any]:
    """Compute Shannon entropy for the digit distribution and compare to uniform.

    Returns dict with keys:
    observed_entropy, max_entropy, entropy_ratio, interpretation.
    """
    if frame is None or frame.empty or "number" not in frame.columns:
        return {
            "observed_entropy": None,
            "max_entropy": math.log2(10),
            "entropy_ratio": None,
            "interpretation": "Insufficient data.",
        }

    counts = frame["number"].value_counts().reindex(range(10), fill_value=0).values
    total = counts.sum()
    if total == 0:
        return {
            "observed_entropy": 0.0,
            "max_entropy": math.log2(10),
            "entropy_ratio": 0.0,
            "interpretation": "No valid number records.",
        }

    probs = counts / total
    obs_ent = entropy(probs)
    max_ent = math.log2(10)
    ratio = obs_ent / max_ent if max_ent > 0 else 0.0

    interp = (
        f"Observed entropy is {obs_ent:.3f} bits ({ratio:.1%} of theoretical maximum {max_ent:.3f} bits). "
        "A ratio near 100% indicates an even spread across digits."
    )

    return {
        "observed_entropy": round(obs_ent, 4),
        "max_entropy": round(max_ent, 4),
        "entropy_ratio": round(ratio, 4),
        "interpretation": interp,
    }


def bayesian_posterior_mean(
    successes: int, trials: int, prior_alpha: float = 1.0, prior_beta: float = 1.0
) -> float:
    """Posterior mean of a Beta-Binomial model.

    With a flat (uniform) prior (alpha=1, beta=1) the posterior mean
    equals (successes + 1) / (trials + 2).
    """
    a = prior_alpha + successes
    b = prior_beta + (trials - successes)
    return float(a / (a + b))
