"""Advanced Multi-Hypothesis Testing, False Discovery Rate (pFDR), and Permutation Tests.

Implements Storey's q-values (positive FDR with pi_0 null proportion estimation)
and non-parametric Monte Carlo permutation tests to control false discovery rates
rigorously across family test batteries without over-conservative Bonferroni loss.

Disclaimer: All statistics are descriptive summaries of historical records.
They do not predict future outcomes and must not be used as betting advice.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


def estimate_pi0(
    p_values: np.ndarray,
    lambdas: np.ndarray | None = None,
) -> float:
    """Estimate pi_0 (the proportion of true null hypotheses) using Storey's method.

    Parameters
    ----------
    p_values : np.ndarray
        Array of p-values in [0, 1].
    lambdas : np.ndarray, optional
        Grid of threshold values in (0, 1). Default is 0.05 to 0.90 with step 0.05.
    """
    m = len(p_values)
    if m == 0:
        return 1.0

    if lambdas is None:
        lambdas = np.linspace(0.05, 0.85, 17)

    pi0_estimates = np.array([np.sum(p_values > lam) / (m * (1.0 - lam)) for lam in lambdas])

    # If sample size is small (m < 20), take conservative median
    if m < 20:
        pi0 = float(np.median(pi0_estimates))
    else:
        # Storey & Tibshirani (2003) natural cubic spline / robust upper-tail median (avoid downward np.min bias)
        from scipy.interpolate import UnivariateSpline

        try:
            k_spline = min(3, max(1, len(lambdas) - 1))
            spline = UnivariateSpline(lambdas, pi0_estimates, k=k_spline)
            pi0 = float(spline(lambdas[-1]))
        except (ValueError, RuntimeError, TypeError) as exc:
            logger.debug("UnivariateSpline fallback in estimate_pi0: %s", exc)
            tail = pi0_estimates[-max(3, len(pi0_estimates) // 3):]
            pi0 = float(np.median(tail))

    # Bound pi_0 in [0.05, 1.0] (conservative downward floor)
    return float(np.clip(pi0, 0.05, 1.0))


def storey_q_values(
    p_values: list[float] | np.ndarray,
    lambda_val: float | None = None,
) -> dict[str, Any]:
    """Compute Storey's q-values (positive False Discovery Rate).

    Parameters
    ----------
    p_values : list of float
        Observed p-values across a family of statistical tests.
    lambda_val : float, optional
        Fixed lambda tuning parameter for pi_0 estimation (e.g. 0.5).

    Returns
    -------
    dict with:
    - m: int (number of hypotheses)
    - pi0: float (estimated proportion of true nulls)
    - q_values: list of float (Storey q-values corresponding to each original test)
    - significant_at_05: int (number of discoveries at FDR 5%)
    - significant_at_01: int (number of discoveries at FDR 1%)
    """
    p_arr = np.asarray(p_values, dtype=float)
    m = len(p_arr)
    if m == 0:
        return {"m": 0, "pi0": 1.0, "pi0_estimate": 1.0, "q_values": [], "significant_at_05": 0, "significant_at_01": 0}

    # Estimate pi_0
    if lambda_val is not None:
        pi0 = float(np.sum(p_arr > lambda_val) / (m * (1.0 - lambda_val)))
        pi0 = float(np.clip(pi0, 0.01, 1.0))
    else:
        pi0 = estimate_pi0(p_arr)

    # Sort p-values
    sort_idx = np.argsort(p_arr)
    p_sorted = p_arr[sort_idx]

    # Compute raw q-values: q(p_(i)) = pi_0 * m * p_(i) / i
    ranks = np.arange(1, m + 1)
    q_raw = (pi0 * m * p_sorted) / ranks

    # Enforce monotonicity from right to left: q_(i) = min(q_(i), q_(i+1))
    q_mono = np.zeros(m)
    q_mono[-1] = min(q_raw[-1], 1.0)
    for i in range(m - 2, -1, -1):
        q_mono[i] = min(q_raw[i], q_mono[i + 1], 1.0)

    # Restore original ordering
    q_final = np.zeros(m)
    q_final[sort_idx] = q_mono

    sig_05 = int(np.sum(q_final <= 0.05))
    sig_01 = int(np.sum(q_final <= 0.01))

    return {
        "m": m,
        "pi0": round(pi0, 4),
        "pi0_estimate": round(pi0, 4),
        "q_values": [round(float(q), 6) for q in q_final],
        "significant_at_05": sig_05,
        "significant_at_01": sig_01,
        "interpretation": (
            f"Evaluated {m} hypotheses with Storey pFDR. Estimated null proportion π̂₀ = {pi0:.4f}. "
            f"Discoveries: {sig_05} at FDR ≤ 0.05, {sig_01} at FDR ≤ 0.01."
        ),
    }


def permutation_test_serial_dependence(
    series: np.ndarray | list[float],
    lag: int = 1,
    n_permutations: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Non-parametric Monte Carlo permutation test for serial correlation at specified lag.

    Shuffles round order B times to compute empirical null distribution of the lag-autocorrelation
    without relying on asymptotic normality assumptions.
    """
    lag = int(lag)
    x = np.asarray(series, dtype=float).ravel()
    x = x[np.isfinite(x)]
    n = len(x)
    if lag < 1:
        raise ValueError(f"lag must be >= 1, got {lag}")
    if n <= lag + 2 or float(np.std(x)) <= 1e-12:
        return {
            "n": n,
            "lag": lag,
            "n_permutations": int(n_permutations),
            "observed_stat": 0.0,
            "observed_correlation": 0.0,
            "perm_mean": 0.0,
            "perm_std": 0.0,
            "perm_p_value": 1.0,
            "p_value": 1.0,
            "interpretation": "Insufficient variance or sample size for serial dependence permutation test.",
        }

    # Observed correlation (guard zero-variance slices)
    x_head, x_tail = x[:-lag], x[lag:]
    if float(np.std(x_head)) <= 1e-12 or float(np.std(x_tail)) <= 1e-12:
        return {
            "n": n,
            "lag": lag,
            "n_permutations": int(n_permutations),
            "observed_stat": 0.0,
            "observed_correlation": 0.0,
            "perm_mean": 0.0,
            "perm_std": 0.0,
            "perm_p_value": 1.0,
            "p_value": 1.0,
            "interpretation": "Lagged slices are constant; serial dependence p = 1.0.",
        }
    obs_r, _ = stats.pearsonr(x_head, x_tail)
    if not np.isfinite(obs_r):
        obs_r = 0.0

    # Permutation null
    rng = np.random.default_rng(seed)
    n_perms = max(1, int(n_permutations))
    perm_stats = np.empty(n_perms, dtype=float)

    for b in range(n_perms):
        shuffled = rng.permutation(x)
        sh_head, sh_tail = shuffled[:-lag], shuffled[lag:]
        if float(np.std(sh_head)) <= 1e-12 or float(np.std(sh_tail)) <= 1e-12:
            perm_stats[b] = 0.0
        else:
            r_b, _ = stats.pearsonr(sh_head, sh_tail)
            perm_stats[b] = float(r_b) if np.isfinite(r_b) else 0.0

    # Two-sided empirical p-value
    extreme_count = np.sum(np.abs(perm_stats) >= np.abs(obs_r))
    p_perm = float((1.0 + extreme_count) / (1.0 + n_perms))

    return {
        "n": n,
        "lag": lag,
        "n_permutations": n_perms,
        "observed_stat": round(float(obs_r), 4),
        "observed_correlation": round(float(obs_r), 4),
        "perm_mean": round(float(np.mean(perm_stats)), 4),
        "perm_std": round(float(np.std(perm_stats)), 4),
        "perm_p_value": round(p_perm, 6),
        "p_value": round(p_perm, 6),
        "interpretation": (
            f"Empirical permutation test (B={n_perms:,}): "
            f"Observed r(lag={lag}) = {obs_r:.4f}, p = {p_perm:.6f}. "
            "Consistent with exchangeable null distribution."
            if p_perm >= 0.05
            else f"Permutation test indicates non-random serial dependence at lag {lag} (p = {p_perm:.6f})."
        ),
    }
