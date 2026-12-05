"""
Multiple-testing corrections and inference utilities for WinGo Analytics.

Provides Holm, Benjamini-Hochberg, and Bonferroni p-value corrections,
bootstrap confidence intervals, Cohen's w effect size, and a convenience
function that assembles multiple test results into a summary table.

Disclaimer: All statistics are purely descriptive summaries of historical data.
They do not predict future outcomes and should never be used as betting advice.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Multiple-testing corrections
# ---------------------------------------------------------------------------

def holm_correction(p_values: list[float]) -> list[float]:
    """Holm step-down correction for multiple comparisons.

    Parameters
    ----------
    p_values : list[float]
        Raw (unadjusted) p-values.

    Returns
    -------
    list[float]
        Adjusted p-values in the **original** order, each clipped to [0, 1].

    Statistical assumptions
    -----------------------
    Controls the family-wise error rate (FWER) under arbitrary dependence
    among tests.  More powerful than Bonferroni because it uses a step-down
    procedure.
    """
    if not p_values:
        return []

    m = len(p_values)
    order = np.argsort(p_values)
    sorted_p = np.array(p_values)[order]

    adjusted = np.empty(m, dtype=float)
    cummax = 0.0
    for i, idx in enumerate(order):
        corrected = sorted_p[i] * (m - i)
        cummax = max(cummax, corrected)
        adjusted[idx] = min(cummax, 1.0)

    return adjusted.tolist()


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg procedure for controlling the False Discovery Rate.

    Parameters
    ----------
    p_values : list[float]
        Raw (unadjusted) p-values.

    Returns
    -------
    list[float]
        Adjusted p-values in the original order, clipped to [0, 1].

    Statistical assumptions
    -----------------------
    Controls the expected proportion of false discoveries (FDR) under
    independence or positive regression dependency (PRDS).
    """
    if not p_values:
        return []

    m = len(p_values)
    order = np.argsort(p_values)
    sorted_p = np.array(p_values)[order]

    adjusted = np.empty(m, dtype=float)
    cummin = 1.0
    for i in range(m - 1, -1, -1):
        rank = i + 1
        corrected = sorted_p[i] * m / rank
        cummin = min(cummin, corrected)
        adjusted[order[i]] = min(cummin, 1.0)

    return adjusted.tolist()


def bonferroni_correction(p_values: list[float]) -> list[float]:
    """Simple Bonferroni correction — multiply each p-value by the number
    of tests.

    Parameters
    ----------
    p_values : list[float]
        Raw (unadjusted) p-values.

    Returns
    -------
    list[float]
        Adjusted p-values, each clipped to [0, 1].

    Statistical assumptions
    -----------------------
    Controls the family-wise error rate (FWER).  Conservative when tests
    are positively correlated.
    """
    if not p_values:
        return []

    m = len(p_values)
    return [min(p * m, 1.0) for p in p_values]


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

def bootstrap_confidence_interval(
    data: np.ndarray,
    statistic_fn: Callable[[np.ndarray], float],
    n_bootstrap: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float] | None:
    """Non-parametric bootstrap confidence interval.

    Parameters
    ----------
    data : np.ndarray
        1-D array of observations.
    statistic_fn : callable
        A function ``f(sample) -> float`` that computes the statistic of
        interest on a 1-D array.
    n_bootstrap : int
        Number of bootstrap resamples (default 10 000).
    alpha : float
        Significance level (default 0.05 → 95 % CI).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    tuple[float, float, float]
        ``(point_estimate, ci_low, ci_high)`` using the percentile method.
        Returns *None* if *data* is empty.

    Statistical assumptions
    -----------------------
    Assumes the sample is representative of the population.  The percentile
    method may undercover for small samples or skewed distributions.
    """
    if data is None or len(data) == 0:
        return None

    rng = np.random.default_rng(seed)
    point = float(statistic_fn(data))

    boot_stats = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        resample = rng.choice(data, size=len(data), replace=True)
        boot_stats[i] = statistic_fn(resample)

    ci_low = float(np.percentile(boot_stats, 100 * alpha / 2))
    ci_high = float(np.percentile(boot_stats, 100 * (1 - alpha / 2)))

    return (point, ci_low, ci_high)


# ---------------------------------------------------------------------------
# Effect size
# ---------------------------------------------------------------------------

def effect_size_cohens_w(
    observed: np.ndarray,
    expected: np.ndarray,
) -> float | None:
    """Cohen's *w* for goodness-of-fit.

    Parameters
    ----------
    observed : np.ndarray
        Observed counts (1-D).
    expected : np.ndarray
        Expected counts under the null (same length).

    Returns
    -------
    float or None
        Cohen's w value.  Returns *None* if inputs are invalid.

    Interpretation guidelines (Cohen, 1988)
    ----------------------------------------
    - w ≈ 0.1  → small effect
    - w ≈ 0.3  → medium effect
    - w ≈ 0.5+ → large effect

    Statistical assumptions
    -----------------------
    All expected values must be > 0.
    """
    if observed is None or expected is None:
        return None
    observed = np.asarray(observed, dtype=float)
    expected = np.asarray(expected, dtype=float)

    if len(observed) != len(expected) or len(observed) == 0:
        return None
    if np.any(expected <= 0):
        return None

    total = expected.sum()
    if total == 0:
        return None

    p_obs = observed / observed.sum()
    p_exp = expected / total

    w = float(np.sqrt(np.sum((p_obs - p_exp) ** 2 / p_exp)))
    return round(w, 6)


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def summary_of_tests(
    test_results: list[dict[str, Any]],
    alpha: float = 0.05,
    correction: str = "holm",
) -> pd.DataFrame | None:
    """Summarise multiple test results into a single table with adjusted
    p-values.

    Parameters
    ----------
    test_results : list[dict]
        Each dict must have at least ``name``, ``statistic``, ``p_value``.
    alpha : float
        Significance threshold **after** correction.
    correction : str
        One of ``"holm"``, ``"bh"`` (Benjamini-Hochberg), ``"bonferroni"``,
        or ``"none"``.

    Returns
    -------
    pd.DataFrame or None
        Columns: ``name``, ``statistic``, ``p_value``, ``adjusted_p``,
        ``significant``.
    """
    if not test_results:
        return None

    names: list[str] = []
    statistics: list[float] = []
    raw_p: list[float] = []

    for r in test_results:
        names.append(r.get("name", "unnamed"))
        statistics.append(r.get("statistic", float("nan")))
        raw_p.append(r.get("p_value", float("nan")))

    # Filter out NaN p-values for correction
    valid_mask = [not (p != p) for p in raw_p]  # True if not NaN
    valid_p = [p for p, v in zip(raw_p, valid_mask) if v]

    if correction == "holm":
        adj_valid = holm_correction(valid_p)
    elif correction == "bh":
        adj_valid = benjamini_hochberg(valid_p)
    elif correction == "bonferroni":
        adj_valid = bonferroni_correction(valid_p)
    else:
        adj_valid = list(valid_p)

    # Map corrected values back to original positions
    adjusted: list[float] = []
    adj_iter = iter(adj_valid)
    for v in valid_mask:
        if v:
            adjusted.append(next(adj_iter))
        else:
            adjusted.append(float("nan"))

    df = pd.DataFrame({
        "name": names,
        "statistic": statistics,
        "p_value": raw_p,
        "adjusted_p": adjusted,
        "significant": [p <= alpha if not (p != p) else False for p in adjusted],
    })

    return df
