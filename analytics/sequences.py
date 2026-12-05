"""Sequential dependence, contiguity, autocorrelation, and bitwise diagnostics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from core.analysis import runs_test as _runs_test_core
from core.analysis import transition_analysis
from core.temporal import annotate_contiguity, order_records_chronologically, split_contiguous_blocks


def transition_matrix(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return the contiguity-aware 10x10 digit transition matrix and independence test."""
    return transition_analysis(frame)


def runs_test(frame: pd.DataFrame) -> dict[str, Any]:
    """Contiguity-aware Wald-Wolfowitz runs test on Big/Small."""
    return _runs_test_core(frame)


def runs_test_numbers(frame: pd.DataFrame) -> dict[str, Any]:
    """Contiguity-aware runs test above/below median on the numeric 0-9 sequence."""
    if frame is None or frame.empty or "number" not in frame.columns:
        return {"n": 0, "runs": None, "z_score": None, "p_value": None, "note": "No numeric observations."}

    blocks = split_contiguous_blocks(frame, min_len=2)
    all_nums = frame["number"].dropna().astype(float)
    if len(all_nums) < 4:
        return {"n": len(all_nums), "runs": None, "z_score": None, "p_value": None, "note": "Insufficient data."}

    median_val = float(all_nums.median())
    total_runs = 0
    total_mean = 0.0
    total_var = 0.0
    used_n = 0
    segs_used = 0

    for seg in blocks:
        vals = seg["number"].dropna().astype(float).tolist()
        binary = [v > median_val for v in vals]
        m = len(binary)
        n1 = sum(binary)
        n2 = m - n1
        if m < 2 or n1 == 0 or n2 == 0:
            continue
        r_seg = 1 + sum(binary[i] != binary[i - 1] for i in range(1, m))
        mu_seg = 1.0 + (2.0 * n1 * n2) / m
        var_seg = (2.0 * n1 * n2 * (2.0 * n1 * n2 - m)) / (m * m * (m - 1.0))
        if var_seg <= 0.0:
            continue
        total_runs += r_seg
        total_mean += mu_seg
        total_var += var_seg
        used_n += m
        segs_used += 1

    if segs_used == 0 or total_var <= 0.0:
        return {
            "n": len(all_nums),
            "runs": None,
            "z_score": None,
            "p_value": None,
            "contiguous_segments": len(blocks),
            "note": "At least one contiguous segment with values both above and below the median is required.",
        }

    z = (total_runs - total_mean) / math.sqrt(total_var)
    p = float(2.0 * stats.norm.sf(abs(z)))
    return {
        "n": int(used_n),
        "runs": int(total_runs),
        "expected_runs": float(total_mean),
        "z_score": float(z),
        "p_value": p,
        "contiguous_segments": len(blocks),
        "note": "Contiguity-aware pooled runs test relative to sample median (4.5 for uniform 0-9).",
    }


def autocorrelation(frame: pd.DataFrame, max_lag: int = 20) -> pd.DataFrame:
    """Contiguity-aware sample autocorrelation across lags 1..max_lag."""
    if frame is None or frame.empty or "number" not in frame.columns:
        return pd.DataFrame(columns=["lag", "autocorrelation", "ci_lower", "ci_upper", "n_pairs"])

    blocks = split_contiguous_blocks(frame, min_len=2)
    global_vals = frame["number"].dropna().astype(float).to_numpy()
    n_total = len(global_vals)
    if n_total < 4:
        return pd.DataFrame(columns=["lag", "autocorrelation", "ci_lower", "ci_upper", "n_pairs"])

    global_mean = float(np.mean(global_vals))
    rows: list[dict[str, Any]] = []

    for lag in range(1, max_lag + 1):
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        for seg in blocks:
            arr = seg["number"].dropna().astype(float).to_numpy()
            if len(arr) > lag:
                xs.append(arr[:-lag])
                ys.append(arr[lag:])
        if not xs:
            break
        x_cat = np.concatenate(xs)
        y_cat = np.concatenate(ys)
        n_pairs = len(x_cat)
        if n_pairs < 3:
            break
        dx = x_cat - global_mean
        dy = y_cat - global_mean
        cov = float(np.sum(dx * dy))
        var_scale = float(math.sqrt(max(1e-12, float(np.sum(dx * dx)) * float(np.sum(dy * dy)))))
        val = float(np.clip(cov / var_scale, -1.0, 1.0)) if var_scale > 0 else 0.0
        ci_bound = 1.96 / math.sqrt(n_pairs)
        rows.append({
            "lag": lag,
            "autocorrelation": val,
            "ci_lower": -ci_bound,
            "ci_upper": ci_bound,
            "n_pairs": int(n_pairs),
        })
    cols = ["lag", "autocorrelation", "ci_lower", "ci_upper", "n_pairs"]
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols)


def _max_run_in_sequence(items: list[str]) -> tuple[str | None, int]:
    if not items:
        return (None, 0)
    best_val: str | None = None
    best_len = 0
    cur_val: str | None = None
    cur_len = 0
    for item in items:
        if item == cur_val:
            cur_len += 1
        else:
            cur_val = item
            cur_len = 1
        if cur_len > best_len:
            best_len = cur_len
            best_val = cur_val
    return best_val, int(best_len)


def longest_streaks(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Compute longest consecutive identical runs strictly within contiguous segments."""
    out: dict[str, dict[str, Any]] = {
        "number": {"value": None, "length": 0},
        "big_small": {"value": None, "length": 0},
        "colour": {"value": None, "length": 0},
    }
    if frame is None or frame.empty:
        return out

    blocks = split_contiguous_blocks(frame, min_len=1)
    for key, col in (("number", "number"), ("big_small", "big_small")):
        if col in frame.columns:
            best_val = None
            best_len = 0
            for seg in blocks:
                if key == "number":
                    seq = [str(int(float(v))) for v in seg[col].dropna().tolist()]
                else:
                    seq = [str(v) for v in seg[col].dropna().tolist()]
                v, run_len = _max_run_in_sequence(seq)
                if run_len > best_len:
                    best_len = run_len
                    best_val = int(float(v)) if key == "number" and v is not None else v
            out[key] = {"value": best_val, "length": int(best_len)}

    color_col = "colors" if "colors" in frame.columns else ("colour" if "colour" in frame.columns else None)
    if color_col is not None:
        per_colour_best = {"red": 0, "green": 0, "violet": 0}
        for seg in blocks:
            token_sets = [
                {tok.strip().lower() for tok in str(c).replace(",", "|").split("|") if tok.strip()}
                for c in seg[color_col].fillna("").astype(str).tolist()
            ]
            for cname in ("red", "green", "violet"):
                cur = 0
                for tset in token_sets:
                    if cname in tset:
                        cur += 1
                        if cur > per_colour_best[cname]:
                            per_colour_best[cname] = cur
                    else:
                        cur = 0
        best_cname = max(per_colour_best, key=lambda k: (per_colour_best[k], 1 if k == "violet" else 0))
        out["colour"] = {
            "value": best_cname if per_colour_best[best_cname] > 0 else None,
            "length": int(per_colour_best[best_cname]),
            "per_colour_max_streak": per_colour_best,
        }

    return out


def contiguity_transition_analysis(frame: pd.DataFrame) -> dict[str, Any]:
    """Compute sorted contiguity-aware 10x10 transition chi-square strictly across uninterrupted pairs."""
    empty_mat = pd.DataFrame(0, index=range(10), columns=range(10))
    if frame is None or frame.empty or len(frame) < 2 or "number" not in frame.columns:
        return {
            "contiguous_pairs": 0, "gap_breaks": 0, "missing_rounds_total": 0,
            "chi2": None, "p_value": None, "cochran_adequate": False, "matrix": empty_mat,
        }

    ordered = frame if "contig_segment_id" in frame.columns else order_records_chronologically(frame)[0]
    blocks = split_contiguous_blocks(ordered, min_len=1)
    matrix = np.zeros((10, 10), dtype=int)
    contiguous_pairs = 0
    for seg in blocks:
        nums = seg["number"].dropna().astype(int).to_numpy()
        nums = nums[(nums >= 0) & (nums <= 9)]
        if len(nums) >= 2:
            matrix += np.bincount(nums[:-1] * 10 + nums[1:], minlength=100).reshape(10, 10)
            contiguous_pairs += len(nums) - 1

    _, _, _, gap_stats = annotate_contiguity(ordered)
    gap_breaks = max(0, len(blocks) - 1)
    missing_rounds = int(gap_stats["missing_periods_count"])

    mat_df = pd.DataFrame(matrix, index=range(10), columns=range(10))
    cochran_ok = False
    if contiguous_pairs >= 20:
        nz_r = matrix.sum(axis=1) > 0
        nz_c = matrix.sum(axis=0) > 0
        red = matrix[np.ix_(nz_r, nz_c)]
        if red.shape[0] > 1 and red.shape[1] > 1:
            chi_res = stats.chi2_contingency(red, correction=False)
            exp = chi_res.expected_freq
            cochran_ok = bool(np.min(exp) >= 1.0 and np.mean(exp >= 5.0) >= 0.80)
            chi_val = round(float(chi_res.statistic), 4)
            p_val = round(float(chi_res.pvalue), 6)
        else:
            chi_val, p_val = None, None
    else:
        chi_val, p_val = None, None

    return {
        "contiguous_pairs": int(contiguous_pairs),
        "gap_breaks": int(gap_breaks),
        "missing_rounds_total": int(missing_rounds),
        "chi2": chi_val,
        "p_value": p_val,
        "cochran_adequate": cochran_ok,
        "matrix": mat_df,
    }


def bitwise_and_xor_diagnostics(frame: pd.DataFrame) -> dict[str, Any]:
    """4-bit marginal bit uniformity and contiguous XOR Hamming-distance test."""
    if frame is None or frame.empty or "number" not in frame.columns:
        return {"n": 0, "bit_stats": [], "mean_xor_hamming": None, "xor_p_value": None}

    nums = frame["number"].dropna().astype(int).to_numpy()
    n = len(nums)
    if n < 5:
        return {"n": n, "bit_stats": [], "mean_xor_hamming": None, "xor_p_value": None}

    expected_ones_prob = {0: 0.5, 1: 0.4, 2: 0.4, 3: 0.2}
    bit_stats: list[dict[str, Any]] = []
    for bit_idx in range(4):
        bits = (nums >> bit_idx) & 1
        obs_p1 = float(np.mean(bits))
        exp_p1 = expected_ones_prob[bit_idx]
        binom_p = float(stats.binomtest(int(np.sum(bits)), n=n, p=exp_p1).pvalue)
        bit_stats.append({
            "bit": f"bit_{bit_idx}",
            "weight": 1 << bit_idx,
            "observed_one_rate": round(obs_p1, 4),
            "expected_one_rate": exp_p1,
            "p_value": round(binom_p, 6),
        })

    # Null expected XOR Hamming distance E[w(d_a XOR d_b)] across uniform 0..9 x 0..9
    all_d = np.arange(10, dtype=int)
    xor_mat = np.bitwise_xor(all_d[:, None], all_d[None, :])
    hamming_mat = np.array([[int(x).bit_count() for x in row] for row in xor_mat], dtype=float)
    exp_xor = float(np.mean(hamming_mat))
    var_xor = float(np.var(hamming_mat))

    blocks = split_contiguous_blocks(frame, min_len=2)
    xor_hammings: list[float] = []
    for seg in blocks:
        arr = seg["number"].dropna().astype(int).to_numpy()
        for prev_d, next_d in zip(arr[:-1], arr[1:]):
            xor_hammings.append(float(int(prev_d ^ next_d).bit_count()))

    n_pairs = len(xor_hammings)
    if n_pairs >= 5 and var_xor > 0:
        mean_xor = float(np.mean(xor_hammings))
        se_xor = math.sqrt(var_xor / n_pairs)
        z_xor = (mean_xor - exp_xor) / se_xor
        p_xor = float(2.0 * stats.norm.sf(abs(z_xor)))
    else:
        mean_xor, z_xor, p_xor = exp_xor, 0.0, 1.0

    return {
        "n": int(n),
        "contiguous_xor_pairs": int(n_pairs),
        "bit_stats": bit_stats,
        "mean_xor_hamming": round(mean_xor, 4),
        "expected_xor_hamming": round(exp_xor, 4),
        "xor_z_score": round(z_xor, 4),
        "xor_p_value": round(p_xor, 6),
    }
