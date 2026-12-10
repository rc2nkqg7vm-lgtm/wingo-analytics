"""
Randomness testing functions for WinGo Analytics.

Provides chi-square uniformity, binomial balance, serial correlation,
poker, and gap tests — all standard randomness diagnostics.

Disclaimer: All statistics are purely descriptive summaries of historical data.
They do not predict future outcomes and should never be used as betting advice.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _validate_df(df: pd.DataFrame, min_rows: int = 1) -> bool:
    """Return True if *df* has enough rows to analyse."""
    if df is None or not isinstance(df, pd.DataFrame):
        return False
    if "number" not in df.columns:
        return False
    return len(df) >= min_rows


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def chi_square_uniformity(df: pd.DataFrame) -> dict[str, Any] | None:
    """Chi-square goodness-of-fit test for digit distribution against a
    uniform null (each digit has probability 1/10).

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a ``number`` column with integer values 0-9.

    Returns
    -------
    dict or None
        Keys: ``statistic``, ``p_value``, ``df`` (degrees of freedom),
        ``interpretation``.

    Statistical assumptions
    -----------------------
    Assumes independent observations.  Expected frequency per cell should be
    ≥ 5 for the asymptotic distribution to apply.
    """
    # Cochran chi-square adequacy: expected count N/10 >= 5 requires N >= 50.
    if not _validate_df(df, min_rows=50):
        return None

    nums = pd.to_numeric(df["number"], errors="coerce").dropna().astype(int)
    nums = nums[(nums >= 0) & (nums <= 9)]
    total = int(len(nums))
    if total < 50:
        return None
    observed = nums.value_counts().reindex(range(10), fill_value=0).values
    expected = np.full(10, total / 10.0)

    chi2, p = stats.chisquare(observed, f_exp=expected)

    if p < 0.01:
        interp = (
            "Strong evidence against uniform distribution "
            f"(χ²={chi2:.4f}, p={p:.6f}). "
            "This does not imply outcomes are predictable."
        )
    elif p < 0.05:
        interp = (
            "Moderate evidence against uniform distribution "
            f"(χ²={chi2:.4f}, p={p:.6f}). "
            "Interpret with caution; this does not imply predictability."
        )
    else:
        interp = (
            f"No significant departure from uniformity (χ²={chi2:.4f}, "
            f"p={p:.6f}). Data is consistent with a uniform distribution."
        )

    return {
        "statistic": round(float(chi2), 4),
        "p_value": round(float(p), 6),
        "df": 9,
        "interpretation": interp,
    }


def binomial_balance(df: pd.DataFrame) -> dict[str, Any] | None:
    """Two-sided binomial test for Big (≥5) vs Small (<5) balance at p=0.5.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a ``number`` column.

    Returns
    -------
    dict or None
        Keys: ``n``, ``big_count``, ``small_count``, ``p_value``.

    Statistical assumptions
    -----------------------
    Under the null, each outcome is independently Big or Small with
    probability 0.5.
    """
    if not _validate_df(df):
        return None

    nums = pd.to_numeric(df["number"], errors="coerce").dropna().astype(int)
    nums = nums[(nums >= 0) & (nums <= 9)]
    n = int(len(nums))
    if n == 0:
        return None
    big = int((nums >= 5).sum())
    small = n - big

    result = stats.binomtest(big, n, p=0.5, alternative="two-sided")

    return {
        "n": n,
        "big_count": big,
        "small_count": small,
        "p_value": round(float(result.pvalue), 6),
    }


def serial_correlation_test(
    df: pd.DataFrame,
    lag: int = 1,
) -> dict[str, Any] | None:
    """Contiguity-aware Ljung-Box serial correlation test across uninterrupted blocks.

    Pairwise lagged products are accumulated strictly within contiguous
    same-channel blocks (via :func:`core.temporal.split_contiguous_blocks`) so
    sequence gaps and interleaved channels never create spurious cross-gap
    correlations. When a single uninterrupted block is present, the statistic is
    algebraically identical to the exact Ljung-Box Q statistic.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a ``number`` column.
    lag : int
        Maximum lag (>= 1) at which to test serial correlation.

    Returns
    -------
    dict or None
        Keys: ``statistic``, ``p_value``, ``lag``, ``n_pairs``,
        ``contiguous_segments``.
    """
    from core.temporal import split_contiguous_blocks

    if lag < 1 or not _validate_df(df, min_rows=lag + 2):
        return None

    blocks = split_contiguous_blocks(df, min_len=2)
    seg_arrays = [
        seg["number"].dropna().to_numpy(dtype=float)
        for seg in blocks
    ]
    seg_arrays = [arr for arr in seg_arrays if len(arr) >= 2]
    if not seg_arrays:
        return None

    all_x = np.concatenate(seg_arrays)
    n_total = len(all_x)
    if n_total < lag + 2:
        return None

    mean = float(np.mean(all_x))
    var = float(np.var(all_x, ddof=0))
    if var <= 0.0:
        return None

    stat = 0.0
    total_pairs_lag = 0
    for k in range(1, lag + 1):
        cross_sum = 0.0
        m_k = 0
        for arr in seg_arrays:
            if len(arr) > k:
                cross_sum += float(np.dot(arr[:-k] - mean, arr[k:] - mean))
                m_k += len(arr) - k
        if m_k == 0:
            return None
        r_k = cross_sum / (m_k * var)
        stat += (m_k * (n_total + 2) / n_total) * (r_k ** 2)
        if k == lag:
            total_pairs_lag = m_k

    p_val = float(stats.chi2.sf(stat, df=lag))

    return {
        "statistic": round(float(stat), 4),
        "p_value": round(p_val, 6),
        "lag": lag,
        "n_pairs": int(total_pairs_lag),
        "contiguous_segments": len(seg_arrays),
    }


def poker_test(
    df: pd.DataFrame,
    group_size: int = 5,
) -> dict[str, Any] | None:
    """Contiguity-aware Poker test forming non-overlapping hands strictly within uninterrupted blocks."""
    from core.temporal import split_contiguous_blocks

    if not _validate_df(df, min_rows=group_size):
        return None

    blocks = split_contiguous_blocks(df, min_len=group_size)
    observed_distinct: Counter[int] = Counter()
    n_groups = 0
    for seg in blocks:
        num_s = pd.to_numeric(seg["number"], errors="coerce")
        nums = num_s[(num_s.notna()) & (num_s % 1 == 0) & num_s.between(0, 9)].astype(int).to_numpy()
        seg_groups = len(nums) // group_size
        n_groups += seg_groups
        for g in range(seg_groups):
            hand = nums[g * group_size : (g + 1) * group_size]
            observed_distinct[len(set(hand.tolist()))] += 1

    if n_groups < 25:
        return None

    def _stirling2(n: int, k: int) -> int:
        if n == 0 and k == 0:
            return 1
        if n == 0 or k == 0:
            return 0
        dp = [[0] * (k + 1) for _ in range(n + 1)]
        dp[0][0] = 1
        for i in range(1, n + 1):
            for j in range(1, min(i, k) + 1):
                dp[i][j] = j * dp[i - 1][j] + dp[i - 1][j - 1]
        return dp[n][k]

    d = 10
    probs: dict[int, float] = {}
    for k in range(1, min(group_size, d) + 1):
        s2 = _stirling2(group_size, k)
        probs[k] = math.comb(d, k) * s2 * math.factorial(k) / (d ** group_size)

    all_categories = sorted(set(probs.keys()) | set(observed_distinct.keys()))
    observed_arr: list[float] = []
    expected_arr: list[float] = []
    pattern_counts: dict[str, int] = {}
    expected_counts_dict: dict[str, float] = {}

    for k in all_categories:
        obs = observed_distinct.get(k, 0)
        exp = probs.get(k, 0.0) * n_groups
        label = f"{k}_distinct"
        observed_arr.append(obs)
        expected_arr.append(exp)
        pattern_counts[label] = obs
        expected_counts_dict[label] = round(exp, 4)

    observed_np = np.array(observed_arr, dtype=float)
    expected_np = np.array(expected_arr, dtype=float)

    # Merge bins where Cochran expected count < 5.0 into neighbours
    while len(expected_np) > 2 and np.min(expected_np) < 5.0:
        min_idx = int(np.argmin(expected_np))
        merge_with = 1 if min_idx == 0 else (min_idx - 1 if min_idx == len(expected_np) - 1 else min_idx + 1)
        expected_np[merge_with] += expected_np[min_idx]
        observed_np[merge_with] += observed_np[min_idx]
        expected_np = np.delete(expected_np, min_idx)
        observed_np = np.delete(observed_np, min_idx)

    if len(expected_np) < 2:
        return None

    dof = len(expected_np) - 1
    chi2, p = stats.chisquare(observed_np, f_exp=expected_np)

    return {
        "n_groups": n_groups,
        "group_size": group_size,
        "contiguous_segments": len(blocks),
        "pattern_counts": pattern_counts,
        "expected_counts": expected_counts_dict,
        "statistic": round(float(chi2), 4),
        "p_value": round(float(p), 6),
        "df": dof,
    }


def gap_test(
    df: pd.DataFrame,
    digit: int = 0,
) -> dict[str, Any] | None:
    """Discrete Geometric gap-length chi-square test for digit appearance spacing.

    Contiguity-aware: computes gaps only within uninterrupted sequence segments so
    outages never inflate gap lengths, and bins discrete Geometric(p=0.1) gap
    lengths so every expected bin count meets Cochran's E_k >= 5 threshold.

    Returns
    -------
    dict or None
        Keys: ``digit``, ``n_gaps``, ``mean_gap``, ``expected_gap``,
        ``chi2_statistic``, ``p_value``, ``df``, ``cochran_adequate``, ``test_method``.
    """
    from core.temporal import split_contiguous_blocks

    if not _validate_df(df, min_rows=20):
        return None

    blocks = split_contiguous_blocks(df, min_len=2)
    all_gaps: list[float] = []
    for seg in blocks:
        num_s = pd.to_numeric(seg["number"], errors="coerce")
        nums = num_s[(num_s.notna()) & (num_s % 1 == 0) & num_s.between(0, 9)].astype(int).to_numpy()
        positions = np.where(nums == digit)[0]
        if len(positions) >= 2:
            all_gaps.extend(np.diff(positions).astype(float).tolist())

    if len(all_gaps) < 15:
        return None

    gaps = np.asarray(all_gaps, dtype=float)
    n_gaps = len(gaps)
    mean_gap = float(np.mean(gaps))
    expected_gap = 10.0  # 1/p for trials between hits under Geometric(p=0.1)

    # Fixed theoretical bin partition predetermined strictly from null Geometric(0.1) & n_gaps (never data-dependent)
    p_hit = 0.10
    bin_obs: list[float] = []
    bin_exp: list[float] = []
    cur_obs = 0.0
    cur_exp = 0.0
    cum_prob = 0.0
    k_cut = 40
    for k in range(1, k_cut):
        prob_k = p_hit * ((1.0 - p_hit) ** (k - 1))
        cum_prob += prob_k
        cur_obs += float(np.sum(gaps == k))
        cur_exp += n_gaps * prob_k
        if cur_exp >= 5.0:
            bin_obs.append(cur_obs)
            bin_exp.append(cur_exp)
            cur_obs = 0.0
            cur_exp = 0.0
        if n_gaps * max(0.0, 1.0 - cum_prob) < 5.0:
            k_cut = k + 1
            break

    rem_obs = float(np.sum(gaps >= k_cut)) + cur_obs
    rem_prob = max(0.0, 1.0 - cum_prob)
    rem_exp = cur_exp + n_gaps * rem_prob
    if rem_exp >= 5.0:
        bin_obs.append(rem_obs)
        bin_exp.append(rem_exp)
    elif bin_exp:
        bin_obs[-1] += rem_obs
        bin_exp[-1] += rem_exp

    if len(bin_exp) < 2:
        return None

    chi_stat, p_val = stats.chisquare(np.asarray(bin_obs), f_exp=np.asarray(bin_exp))
    df_val = len(bin_exp) - 1

    return {
        "digit": digit,
        "n_gaps": int(n_gaps),
        "mean_gap": round(mean_gap, 4),
        "expected_gap": expected_gap,
        "chi2_statistic": round(float(chi_stat), 6),
        "p_value": round(float(p_val), 6),
        "df": int(df_val),
        "cochran_adequate": bool(np.min(bin_exp) >= 5.0),
        "test_method": "grouped_discrete_chi2",
    }


# ---------------------------------------------------------------------------
# NIST SP 800-22 Battery Tests
# ---------------------------------------------------------------------------

def spectral_dft_test(
    df: pd.DataFrame,
    metric: str = "big_small",
) -> dict[str, Any] | None:
    """Contiguity-aware NIST SP 800-22 Discrete Fourier Transform (Spectral) Test.

    Excludes DC (s[0]), handles odd segment lengths cleanly via ``(nb - 1) // 2``,
    and computes per-segment spectra strictly within contiguous blocks.
    """
    from core.temporal import split_contiguous_blocks

    if not _validate_df(df, min_rows=100):
        return None

    blocks = split_contiguous_blocks(df, min_len=16)
    seg_bits: list[np.ndarray] = []
    for seg in blocks:
        if metric == "big_small" and "big_small" in seg.columns:
            seq = seg["big_small"].dropna().to_numpy()
            if len(seq) >= 16:
                seg_bits.append(np.where(seq == "Big", 1.0, -1.0))
        else:
            num_s = pd.to_numeric(seg["number"], errors="coerce")
            nums = num_s[(num_s.notna()) & (num_s % 1 == 0) & num_s.between(0, 9)].astype(int).to_numpy()
            if len(nums) >= 16:
                seg_bits.append(np.where(nums % 2 == 1, 1.0, -1.0))

    n = int(sum(len(b) for b in seg_bits))
    if n < 100 or not seg_bits:
        return None

    total_freqs = 0
    observed_below = 0
    for bits in seg_bits:
        nb = len(bits)
        s = np.fft.fft(bits)
        half = (nb - 1) // 2
        if half <= 0:
            continue
        # Strictly exclude DC bin s[0] and symmetric Nyquist redundancy
        m = np.abs(s[1 : half + 1])
        threshold = math.sqrt(math.log(1.0 / 0.05) * nb)
        total_freqs += half
        observed_below += int(np.sum(m < threshold))

    if total_freqs <= 0:
        return None

    n0 = 0.95 * float(total_freqs)
    n1 = float(observed_below)
    d = (n1 - n0) / math.sqrt(float(total_freqs) * 0.95 * 0.05)
    p_value = float(math.erfc(abs(d) / math.sqrt(2.0)))

    if p_value >= 0.01:
        conclusion = "Sequence shows no significant periodic spectral spikes (consistent with random null)."
    else:
        conclusion = "Significant periodic component detected in frequency domain (p < 0.01)."

    return {
        "n": n,
        "metric": metric,
        "contiguous_segments": len(seg_bits),
        "observed_below_threshold": int(n1),
        "expected_below_threshold": round(n0, 2),
        "statistic": round(float(d), 4),
        "p_value": round(p_value, 6),
        "conclusion": conclusion,
    }


def approximate_entropy_test(
    df: pd.DataFrame,
    m: int = 2,
    metric: str = "big_small",
) -> dict[str, Any] | None:
    """Contiguity-aware NIST SP 800-22 Approximate Entropy (ApEn) Test."""
    from core.temporal import split_contiguous_blocks

    if not _validate_df(df, min_rows=100):
        return None

    blocks = split_contiguous_blocks(df, min_len=max(2, m + 2))
    seg_bits: list[np.ndarray] = []
    for seg in blocks:
        if metric == "parity":
            b = (seg["number"].dropna().astype(int) % 2 == 1).astype(np.int64).to_numpy()
        elif metric == "big_small" and "big_small" in seg.columns:
            b = (seg["big_small"].dropna().astype(str).str.strip().str.lower() == "big").astype(np.int64).to_numpy()
        elif "number" in seg.columns:
            b = (seg["number"].dropna().astype(int) >= 5).astype(np.int64).to_numpy()
        else:
            continue
        if len(b) >= m + 2:
            seg_bits.append(b)

    n = int(sum(len(b) for b in seg_bits))
    if n < max(100, 2 ** (m + 5)) or not seg_bits:
        return None

    use_cyclic = len(seg_bits) == 1

    def _phi(block_len: int) -> tuple[float, int]:
        total_counts = np.zeros(2 ** block_len, dtype=np.int64)
        weights = (1 << np.arange(block_len - 1, -1, -1, dtype=np.int64))
        total_win = 0
        for b in seg_bits:
            if use_cyclic:
                ext = np.concatenate([b, b[: block_len - 1]])
            else:
                if len(b) < block_len:
                    continue
                ext = b
            windows = np.lib.stride_tricks.sliding_window_view(ext, block_len)
            codes = windows @ weights
            total_counts += np.bincount(codes, minlength=2 ** block_len)
            total_win += len(codes)
        if total_win == 0:
            return 0.0, 0
        probs = total_counts[total_counts > 0].astype(float) / float(total_win)
        return float(np.sum(probs * np.log(probs))), total_win

    phi_m, n_eff_m = _phi(m)
    phi_m1, _ = _phi(m + 1)
    apen = phi_m - phi_m1
    n_stat = n_eff_m if not use_cyclic else n

    chi2 = max(0.0, 2.0 * n_stat * (math.log(2.0) - apen))
    df_val = 2 ** m
    p_value = float(stats.chi2.sf(chi2, df=df_val))

    if p_value >= 0.01:
        conclusion = "Pattern frequency entropy is consistent with an independent random source."
    else:
        conclusion = "Non-uniform pattern frequencies detected across block lengths."

    return {
        "n": n,
        "m": m,
        "metric": metric,
        "contiguous_segments": len(seg_bits),
        "apen": round(float(apen), 6),
        "statistic": round(float(chi2), 4),
        "p_value": round(float(p_value), 6),
        "df": df_val,
        "conclusion": conclusion,
    }

