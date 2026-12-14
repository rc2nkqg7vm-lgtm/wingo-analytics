"""Nonlinear complexity & algorithmic randomness diagnostics.

Implements finite-sample null-calibrated Lempel-Ziv complexity, contiguity-aware
Sample Entropy (SampEn), Multiscale Entropy (MSE), and Bandt-Pompe Permutation
Entropy / Complexity-Entropy plane mapping.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd

from core.temporal import split_contiguous_blocks


def _validate_df(df: pd.DataFrame, min_rows: int = 30) -> bool:
    if df is None or df.empty or len(df) < min_rows:
        return False
    return "number" in df.columns


from core.rust_accel import HAS_WINGO_RUST, wingo_rs


def _lz76_count(s: str) -> tuple[int, list[int]]:
    """Compute exact Lempel-Ziv 1976 phrase count and growth trajectory using Rust or C-accelerated search."""
    if HAS_WINGO_RUST and wingo_rs is not None:
        c, traj = wingo_rs.lz76_count_py(s)
        return int(c), list(traj)
    n = len(s)
    if n == 0:
        return 0, []
    pos = 1
    c = 1
    trajectory = [1]
    while pos < n:
        max_len = n - pos
        if s.find(s[pos : pos + 1], 0, pos) == -1:
            c += 1
            pos += 1
            trajectory.append(c)
            continue
        lo, hi = 1, 2
        while hi <= max_len and s.find(s[pos : pos + hi], 0, pos + hi - 1) != -1:
            lo = hi
            hi *= 2
        hi = min(hi, max_len)
        best = lo
        while lo <= hi:
            mid = (lo + hi) // 2
            if s.find(s[pos : pos + mid], 0, pos + mid - 1) != -1:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        if pos + best >= n:
            c += 1
            break
        c += 1
        pos += best + 1
        trajectory.append(c)
    return c, trajectory


def _extract_binary_bits(frame: pd.DataFrame, metric: str) -> list[str]:
    if metric == "big_small" and "big_small" in frame.columns:
        return [
            "1" if v == "big" else "0"
            for v in frame["big_small"].dropna().astype(str).str.strip().str.lower()
            if v in {"big", "small"}
        ]
    if metric == "parity":
        return [str(int(v) % 2) for v in frame["number"].dropna().astype(int).tolist()]
    return ["1" if int(v) >= 5 else "0" for v in frame["number"].dropna().astype(int).tolist()]


def lempel_ziv_complexity(
    df: pd.DataFrame,
    metric: str = "big_small",
    n_perm: int = 80,
    seed: int = 42,
) -> dict[str, Any] | None:
    """Compute contiguity-aware Lempel-Ziv complexity with within-segment permutation null CIs."""
    if not _validate_df(df, min_rows=30):
        return None

    blocks = split_contiguous_blocks(df, min_len=2)
    block_bits = [b for b in (_extract_binary_bits(seg, metric) for seg in blocks) if b]
    if not block_bits:
        return None

    n = int(sum(len(b) for b in block_bits))
    if n < 30:
        return None

    c = 0
    trajectory: list[int] = []
    for b in block_bits:
        seg_c, seg_traj = _lz76_count("".join(b))
        trajectory.extend([c + x for x in seg_traj])
        c += seg_c

    theoretical_bound = n / math.log2(n)
    c_norm = c / theoretical_bound if theoretical_bound > 0 else 0.0

    # Within-block empirical finite-sample permutation null baseline (preserves segment isolation)
    block_arrays = [np.array(b) for b in block_bits]
    rng = np.random.default_rng(seed)
    n_rep = max(10, int(n_perm))
    null_vals = np.empty(n_rep, dtype=float)
    for rep in range(n_rep):
        null_vals[rep] = float(sum(_lz76_count("".join(rng.permutation(arr)))[0] for arr in block_arrays))

    null_mean = float(np.mean(null_vals))
    null_std = float(np.std(null_vals, ddof=1))
    z_score = (c - null_mean) / null_std if null_std > 1e-9 else 0.0
    extreme = int(np.sum(np.abs(null_vals - null_mean) >= abs(c - null_mean) - 1e-9))
    perm_p = float((extreme + 1) / (len(null_vals) + 1))

    if perm_p < 0.05 and c < null_mean:
        interp = (
            f"Significantly lower algorithmic complexity than finite-sample i.i.d. permutations "
            f"(LZ={c}, null mean={null_mean:.1f}, z={z_score:.2f}, p={perm_p:.4f}; {len(block_bits)} segment(s))."
        )
    else:
        interp = (
            f"Algorithmic complexity aligns with finite-sample i.i.d. noise "
            f"(LZ={c}, null mean={null_mean:.1f} ± {null_std:.1f}, z={z_score:.2f}, p={perm_p:.4f}; asymptotic ratio={c_norm:.3f})."
        )

    return {
        "n": int(n),
        "metric": metric,
        "contiguous_segments": len(block_bits),
        "lz_complexity": int(c),
        "theoretical_bound": round(theoretical_bound, 2),
        "normalized_complexity": round(c_norm, 4),
        "null_mean": round(null_mean, 2),
        "null_std": round(null_std, 2),
        "z_score": round(z_score, 3),
        "p_value": round(perm_p, 4),
        "trajectory": trajectory,
        "interpretation": interp,
    }


def _extract_segment_arrays(df: pd.DataFrame, metric: str, min_len: int) -> list[np.ndarray]:
    blocks = split_contiguous_blocks(df, min_len=min_len)
    out: list[np.ndarray] = []
    for seg in blocks:
        if metric == "big_small" and "big_small" in seg.columns:
            arr = seg["big_small"].dropna().map({"Big": 1.0, "Small": 0.0}).dropna().to_numpy(dtype=float)
        elif metric == "parity":
            arr = (seg["number"].dropna().astype(int).to_numpy() % 2).astype(float)
        else:
            arr = seg["number"].dropna().astype(float).to_numpy()
        if len(arr) >= min_len:
            out.append(arr)
    return out


def _sampen_from_segments(seg_arrays: list[np.ndarray], m: int, r_tol: float) -> tuple[int, int, float | None]:
    templates_m: list[np.ndarray] = []
    templates_m1: list[np.ndarray] = []
    for arr in seg_arrays:
        k = len(arr)
        if k <= m + 1:
            continue
        idx_m = np.arange(m)[None, :] + np.arange(k - m)[:, None]
        templates_m.append(arr[idx_m])
        idx_m1 = np.arange(m + 1)[None, :] + np.arange(k - m)[:, None]
        templates_m1.append(arr[idx_m1])

    if not templates_m:
        return 0, 0, None

    xm = np.vstack(templates_m)
    xm1 = np.vstack(templates_m1)
    n_vec = xm.shape[0]
    if n_vec < 2:
        return 0, 0, None

    # Exact O(N log N) path when templates are integer-valued and r_tol < 1 (|a-b| <= r_tol <=> a == b)
    if r_tol < 1.0 - 1e-9 and np.all(np.floor(xm1) == xm1):
        _, counts_m = np.unique(xm.astype(np.int64), axis=0, return_counts=True)
        _, counts_m1 = np.unique(xm1.astype(np.int64), axis=0, return_counts=True)
        b_count = int(np.sum(counts_m * (counts_m - 1) // 2))
        a_count = int(np.sum(counts_m1 * (counts_m1 - 1) // 2))
        if b_count == 0 or a_count == 0:
            return b_count, a_count, None
        return b_count, a_count, float(-math.log(a_count / b_count))

    # Pairwise Chebyshev infinity-norm distance in blocks to bound memory cleanly
    b_count = 0
    a_count = 0
    chunk = 400
    for i0 in range(0, n_vec, chunk):
        i1 = min(n_vec, i0 + chunk)
        block_m = xm[i0:i1]
        block_m1 = xm1[i0:i1]
        # Compare strictly upper triangular pairs (row offset j > i)
        if i1 - i0 > 1:
            d_intra_m = np.max(np.abs(block_m[:, None, :] - block_m[None, :, :]), axis=2) <= r_tol
            tri = np.triu(np.ones((i1 - i0, i1 - i0), dtype=bool), k=1)
            b_count += int(np.sum(d_intra_m & tri))
            d_intra_m1 = np.max(np.abs(block_m1[:, None, :] - block_m1[None, :, :]), axis=2) <= r_tol
            a_count += int(np.sum(d_intra_m1 & tri))
        if i1 < n_vec:
            rest_m = xm[i1:]
            rest_m1 = xm1[i1:]
            d_cross_m = np.max(np.abs(block_m[:, None, :] - rest_m[None, :, :]), axis=2) <= r_tol
            b_count += int(np.sum(d_cross_m))
            d_cross_m1 = np.max(np.abs(block_m1[:, None, :] - rest_m1[None, :, :]), axis=2) <= r_tol
            a_count += int(np.sum(d_cross_m1))

    if b_count == 0 or a_count == 0:
        return b_count, a_count, None
    return b_count, a_count, float(-math.log(a_count / b_count))


def sample_entropy(
    df: pd.DataFrame,
    m: int = 2,
    r: float = 0.2,
    metric: str = "number",
) -> dict[str, Any] | None:
    """Compute contiguity-aware Sample Entropy (SampEn(m, r*sigma)) without bridging gaps."""
    if not _validate_df(df, min_rows=30):
        return None

    seg_arrays = _extract_segment_arrays(df, metric, min_len=m + 2)
    if not seg_arrays:
        return None

    all_vals = np.concatenate(seg_arrays)
    n = len(all_vals)
    std_x = float(np.std(all_vals, ddof=1)) if n > 1 else 0.0
    if std_x <= 1e-12:
        return None
    r_tol = float(r) * std_x

    b_cnt, a_cnt, se = _sampen_from_segments(seg_arrays, m, r_tol)
    return {
        "n": int(n),
        "m": int(m),
        "r_tolerance": round(r_tol, 4),
        "matching_m": int(b_cnt),
        "matching_m_plus_1": int(a_cnt),
        "sample_entropy": round(se, 4) if se is not None else None,
        "contiguous_segments": len(seg_arrays),
        "interpretation": (
            f"Contiguity-aware SampEn({m}, {r}σ) = {se:.4f} across {len(seg_arrays)} segment(s)."
            if se is not None
            else "Undefined SampEn (zero matching pairs at tolerance radius r)."
        ),
    }


def multiscale_entropy(
    df: pd.DataFrame,
    max_scale: int = 10,
    m: int = 2,
    r: float = 0.2,
    metric: str = "number",
) -> dict[str, Any] | None:
    """Compute contiguity-aware Multiscale Entropy (Costa et al. 2002) using fixed base tolerance."""
    if not _validate_df(df, min_rows=40):
        return None

    seg_arrays = _extract_segment_arrays(df, metric, min_len=m + 2)
    if not seg_arrays:
        return None
    all_vals = np.concatenate(seg_arrays)
    n = len(all_vals)
    std_x = float(np.std(all_vals, ddof=1)) if n > 1 else 0.0
    if std_x <= 1e-12:
        return None
    r_tol = float(r) * std_x

    scales_out: list[dict[str, Any]] = []
    for tau in range(1, max(1, int(max_scale)) + 1):
        coarse_segs: list[np.ndarray] = []
        for arr in seg_arrays:
            usable_len = (len(arr) // tau) * tau
            if usable_len >= tau * (m + 2):
                trimmed = arr[:usable_len].reshape(-1, tau).mean(axis=1)
                coarse_segs.append(trimmed)
        n_coarse = int(sum(len(s) for s in coarse_segs))
        if n_coarse < 15:
            break
        _, _, se = _sampen_from_segments(coarse_segs, m, r_tol)
        scales_out.append({
            "scale": int(tau),
            "sample_entropy": round(se, 4) if se is not None else None,
            "n_coarse": n_coarse,
        })

    if not scales_out:
        return None

    return {
        "n": int(n),
        "max_scale": int(scales_out[-1]["scale"]),
        "scales": scales_out,
        "contiguous_segments": len(seg_arrays),
        "interpretation": (
            f"Multiscale entropy across scales 1..{scales_out[-1]['scale']} within {len(seg_arrays)} contiguous segment(s). "
            "Monotonic decline suggests short-range white noise rather than multi-scale long memory."
        ),
    }


def permutation_entropy_and_complexity(
    df: pd.DataFrame,
    d: int = 4,
    tau: int = 1,
    metric: str = "number",
) -> dict[str, Any] | None:
    """Contiguity-aware Bandt-Pompe Permutation Entropy and J-S Complexity-Entropy plane."""
    if not _validate_df(df, min_rows=40):
        return None

    min_seg_len = (d - 1) * tau + 2
    seg_arrays = _extract_segment_arrays(df, metric, min_len=min_seg_len)
    if not seg_arrays:
        return None

    all_vals = np.concatenate(seg_arrays)
    total_n = int(len(all_vals))
    num_vectors = int(sum(max(0, len(arr) - (d - 1) * tau) for arr in seg_arrays))
    if num_vectors < 20:
        return None

    # Degenerate constant sequence guard: must deterministically return H_norm = 0.0, C_JS = 0.0
    if float(np.ptp(all_vals)) <= 1e-12:
        return {
            "n": total_n,
            "embedding_dimension_d": int(d),
            "tau_delay": int(tau),
            "num_permutations": num_vectors,
            "contiguous_segments": len(seg_arrays),
            "permutation_entropy": 0.0,
            "statistical_complexity": 0.0,
            "disequilibrium": 1.0,
            "plane_regime": "Constant / Degenerate Regime",
            "interpretation": (
                f"Degenerate constant series detected (range=0): H_norm = 0.0000, C_JS = 0.0000 "
                f"across {len(seg_arrays)} segment(s)."
            ),
        }

    # Deterministic Bandt-Pompe ordinal patterns with stable time-order tie breaking (zero random jitter)
    motif_chunks: list[np.ndarray] = []
    span = (d - 1) * tau + 1
    for arr in seg_arrays:
        if len(arr) < span:
            continue
        windows = sliding_window_view(arr, span)[:, ::tau]
        motif_chunks.append(np.argsort(windows, axis=1, kind="stable"))

    all_motifs = np.vstack(motif_chunks)
    _, count_arr = np.unique(all_motifs, axis=0, return_counts=True)
    probs = count_arr.astype(float) / float(num_vectors)
    fact_d = math.factorial(d)
    zeros = fact_d - len(probs)
    if zeros > 0:
        probs = np.concatenate([probs, np.zeros(zeros, dtype=float)])

    nz = probs[probs > 0]
    s_p = float(-np.sum(nz * np.log(nz)))
    h_norm = float(s_p / math.log(fact_d)) if fact_d > 1 else 0.0

    p_unif = np.full(fact_d, 1.0 / fact_d, dtype=float)
    m_mix = 0.5 * (probs + p_unif)
    m_nz = m_mix[m_mix > 0]
    s_mix = float(-np.sum(m_nz * np.log(m_nz)))
    d_js = max(0.0, s_mix - 0.5 * s_p - 0.5 * math.log(fact_d))

    # Exact Rosso et al. (2007) positive normalization constant Q0
    denom_q0 = ((fact_d + 1.0) / fact_d) * math.log(fact_d + 1.0) - 2.0 * math.log(2.0 * fact_d) + math.log(fact_d)
    q0 = float(-2.0 / denom_q0) if abs(denom_q0) > 1e-12 else 1.0
    disequilibrium = max(0.0, min(1.0, q0 * d_js))
    statistical_complexity = float(h_norm * disequilibrium)

    if h_norm >= 0.90:
        plane_regime = "Stochastic / White-Noise Regime (H_norm >= 0.90)"
    elif statistical_complexity >= 0.15:
        plane_regime = "Structured / Chaotic Dynamics Regime"
    else:
        plane_regime = "Periodic / Regular Regime"

    return {
        "n": int(total_n),
        "embedding_dimension_d": int(d),
        "tau_delay": int(tau),
        "num_permutations": int(num_vectors),
        "contiguous_segments": len(seg_arrays),
        "permutation_entropy": round(h_norm, 4),
        "statistical_complexity": round(statistical_complexity, 4),
        "disequilibrium": round(disequilibrium, 4),
        "plane_regime": plane_regime,
        "interpretation": (
            f"Contiguity-aware PE(d={d}, tau={tau}): H_norm = {h_norm:.4f}, C_JS = {statistical_complexity:.4f} "
            f"[{plane_regime}] across {len(seg_arrays)} segment(s) with deterministic stable ordinal tie ordering."
        ),
    }
