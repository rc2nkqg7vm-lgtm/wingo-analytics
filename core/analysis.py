from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from analytics.significance import benjamini_hochberg, holm_correction
from .config import UNIFORM_NUMBER_NULL
from .temporal import split_contiguous_blocks


def _wilson_interval(successes: int, trials: int, alpha: float = 0.05) -> tuple[float, float]:
    if trials <= 0:
        return (float("nan"), float("nan"))
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    p = successes / trials
    den = 1.0 + (z * z) / trials
    center = (p + (z * z) / (2.0 * trials)) / den
    half = z * math.sqrt((p * (1.0 - p) / trials) + (z * z) / (4.0 * trials * trials)) / den
    return max(0.0, center - half), min(1.0, center + half)


def _cochran_check(expected: np.ndarray) -> dict[str, Any]:
    """Evaluate Cochran's contingency/goodness-of-fit adequacy conditions."""
    flat = np.asarray(expected, dtype=float).ravel()
    if flat.size == 0:
        return {"cochran_adequate": False, "min_expected": 0.0, "pct_ge_5": 0.0}
    min_exp = float(np.min(flat))
    pct_ge_5 = float(np.mean(flat >= 5.0))
    adequate = (min_exp >= 1.0) and (pct_ge_5 >= 0.80)
    return {
        "cochran_adequate": bool(adequate),
        "min_expected": min_exp,
        "pct_ge_5": pct_ge_5,
    }


def number_distribution(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Marginal digit frequency distribution with Wilson CIs, Holm p-values, and Cochran chi-square."""
    if frame is not None and not frame.empty and "number" in frame.columns:
        num_s = pd.to_numeric(frame["number"], errors="coerce")
        valid_nums = num_s[(num_s.notna()) & (num_s % 1 == 0) & num_s.between(0, 9)].astype(int)
    else:
        valid_nums = pd.Series(dtype=int)
    n = int(len(valid_nums))
    counts = valid_nums.value_counts().reindex(range(10), fill_value=0).sort_index()
    rows = []
    raw_p_values = []
    for digit, count in counts.items():
        low, high = _wilson_interval(int(count), n)
        p0 = float(UNIFORM_NUMBER_NULL[int(digit)])
        raw_p = float(stats.binomtest(int(count), n=n, p=p0).pvalue) if n else float("nan")
        raw_p_values.append(raw_p)
        rows.append({
            "number": int(digit),
            "count": int(count),
            "observed_share": float(count / n) if n else 0.0,
            "expected_count_if_uniform": float(n * p0),
            "ci95_low": low,
            "ci95_high": high,
            "digit_p_raw": raw_p,
        })

    if n:
        holm_p = holm_correction(raw_p_values)
        for idx, value in enumerate(holm_p):
            rows[idx]["digit_p_holm"] = float(value)
    else:
        for row in rows:
            row["digit_p_holm"] = float("nan")

    table = pd.DataFrame(rows)
    if n >= 10:
        expected = np.array([n * UNIFORM_NUMBER_NULL[d] for d in range(10)], dtype=float)
        chi = stats.chisquare(counts.to_numpy(), f_exp=expected)
        cochran = _cochran_check(expected)
        cohens_w = float(math.sqrt(max(0.0, float(chi.statistic)) / n))
        result: dict[str, Any] = {
            "statistic": float(chi.statistic),
            "p_value": float(chi.pvalue),
            "df": 9,
            "n": n,
            "cohens_w": cohens_w,
            "min_expected_count": cochran["min_expected"],
            "cochran_adequate": cochran["cochran_adequate"],
            "null": "Each digit 0-9 has probability 0.10",
        }
        if not cochran["cochran_adequate"]:
            result["note"] = "Sample below Cochran threshold (N < 50, expected cell < 5); asymptotic chi-square p-value is approximate."
    else:
        result = {
            "statistic": None,
            "p_value": None,
            "df": 9,
            "n": n,
            "cohens_w": None,
            "min_expected_count": float(n / 10.0),
            "cochran_adequate": False,
            "null": "Each digit 0-9 has probability 0.10",
            "note": "At least 10 observations are required (50+ recommended for Cochran chi-square validity).",
        }
    return table, result


def big_small_analysis(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate Big (5-9) vs Small (0-4) proportion with Wilson CI and exact binomial test."""
    s = frame["big_small"].dropna() if (frame is not None and not frame.empty and "big_small" in frame.columns) else pd.Series(dtype=object)
    counts = s.value_counts().reindex(["Big", "Small"], fill_value=0)
    n = int(counts.sum())
    table = pd.DataFrame({
        "category": counts.index,
        "count": counts.values,
        "share": counts.values / n if n else np.zeros(2),
    })
    if n:
        big_cnt = int(counts["Big"])
        big_share = float(big_cnt / n)
        low, high = _wilson_interval(big_cnt, n)
        test = stats.binomtest(big_cnt, n=n, p=0.5, alternative="two-sided")
        cohens_h = float(2.0 * (math.asin(math.sqrt(big_share)) - math.asin(math.sqrt(0.5))))
        result = {
            "n": n,
            "big_count": big_cnt,
            "small_count": int(counts["Small"]),
            "big_share": big_share,
            "ci95_low": low,
            "ci95_high": high,
            "effect_diff": float(big_share - 0.5),
            "cohens_h": cohens_h,
            "p_value": float(test.pvalue),
            "null": "50:50 split (H0: P(Big) = 0.50 under uniform 0-9 draw)",
        }
    else:
        result = {
            "n": 0,
            "big_count": 0,
            "small_count": 0,
            "big_share": None,
            "ci95_low": None,
            "ci95_high": None,
            "effect_diff": None,
            "cohens_h": None,
            "p_value": None,
            "null": "50:50 split (H0: P(Big) = 0.50 under uniform 0-9 draw)",
        }
    return table, result


def _parse_colour_tokens(val: object) -> tuple[str, ...]:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ()
    tokens = sorted({tok.strip().lower() for tok in str(val).split("|") if tok.strip()})
    return tuple(tokens)


def colour_analysis(frame: pd.DataFrame) -> pd.DataFrame:
    """Multilabel marginal colour prevalence with theoretical uniform null expectations, CIs, and Holm p-values."""
    if frame is None or frame.empty or "colors" not in frame.columns:
        return pd.DataFrame(columns=[
            "colour", "records_with_colour", "share_of_all_records",
            "expected_share", "ci95_low", "ci95_high", "p_raw", "p_holm",
        ])

    non_empty_rows = [
        _parse_colour_tokens(v)
        for v in frame["colors"].fillna("").astype(str)
    ]
    valid_rows = [toks for toks in non_empty_rows if toks]
    n = len(valid_rows)
    counts = {"red": 0, "green": 0, "violet": 0}
    for toks in valid_rows:
        tok_set = set(toks)
        for colour in counts:
            if colour in tok_set:
                counts[colour] += 1

    expected_probs = {"red": 0.50, "green": 0.50, "violet": 0.20}
    raw_p_vals: list[float] = []
    rows = []
    for colour in ("red", "green", "violet"):
        v = counts[colour]
        p0 = expected_probs[colour]
        low, high = _wilson_interval(v, n)
        raw_p = float(stats.binomtest(v, n=n, p=p0).pvalue) if n > 0 else float("nan")
        raw_p_vals.append(raw_p)
        rows.append({
            "colour": colour.title(),
            "records_with_colour": v,
            "share_of_all_records": float(v / n) if n else 0.0,
            "expected_share": p0,
            "ci95_low": low,
            "ci95_high": high,
            "p_raw": raw_p,
        })

    if n > 0:
        holm_p = holm_correction(raw_p_vals)
        for idx, hp in enumerate(holm_p):
            rows[idx]["p_holm"] = float(hp)
    else:
        for row in rows:
            row["p_holm"] = float("nan")
    return pd.DataFrame(rows)


def colour_joint_test(frame: pd.DataFrame) -> dict[str, Any]:
    """Chi-square goodness-of-fit over the 4 mutually exclusive joint colour states.

    States under WinGo rules: ``red`` ({2,4,6,8}, p=0.4), ``green`` ({1,3,7,9}, p=0.4),
    ``red|violet`` ({0}, p=0.1), ``green|violet`` ({5}, p=0.1).
    """
    if frame is None or frame.empty or "colors" not in frame.columns:
        return {"n": 0, "statistic": None, "p_value": None, "df": 3, "cochran_adequate": False}

    states = ("red", "green", "red|violet", "green|violet")
    expected_probs = np.array([0.40, 0.40, 0.10, 0.10], dtype=float)
    counts = {s: 0 for s in states}
    n = 0
    for val in frame["colors"].fillna("").astype(str):
        toks = set(_parse_colour_tokens(val))
        if not toks:
            continue
        if toks == {"red"}:
            counts["red"] += 1
            n += 1
        elif toks == {"green"}:
            counts["green"] += 1
            n += 1
        elif toks == {"red", "violet"}:
            counts["red|violet"] += 1
            n += 1
        elif toks == {"green", "violet"}:
            counts["green|violet"] += 1
            n += 1

    if n < 10:
        return {
            "n": n,
            "statistic": None,
            "p_value": None,
            "df": 3,
            "cohens_w": None,
            "cochran_adequate": False,
            "null": "Joint colour partition (0.40 red, 0.40 green, 0.10 red|violet, 0.10 green|violet)",
            "note": "Insufficient labelled colour observations (N < 10).",
        }

    obs = np.array([counts[s] for s in states], dtype=float)
    exp = n * expected_probs
    chi = stats.chisquare(obs, f_exp=exp)
    cochran = _cochran_check(exp)
    return {
        "n": n,
        "counts": counts,
        "statistic": float(chi.statistic),
        "p_value": float(chi.pvalue),
        "df": 3,
        "cohens_w": float(math.sqrt(max(0.0, float(chi.statistic)) / n)),
        "cochran_adequate": cochran["cochran_adequate"],
        "min_expected_count": cochran["min_expected"],
        "null": "Joint colour partition (0.40 red, 0.40 green, 0.10 red|violet, 0.10 green|violet)",
    }


def runs_test(frame: pd.DataFrame) -> dict[str, Any]:
    """Contiguity-aware pooled Wald-Wolfowitz runs test on Big/Small sequence."""
    if frame is None or frame.empty or "big_small" not in frame.columns:
        return {
            "n": 0, "runs": None, "z_score": None, "p_value": None,
            "contiguous_segments": 0, "excluded_cross_gap_transitions": 0,
            "note": "No Big/Small observations available.",
        }

    blocks = split_contiguous_blocks(frame, min_len=2)
    total_n = int(frame["big_small"].dropna().shape[0])
    total_runs = 0
    total_mean = 0.0
    total_var = 0.0
    used_n = 0
    segments_used = 0

    for seg in blocks:
        valid_seg = seg[seg["big_small"].isin(["Big", "Small"])]
        seq = valid_seg["big_small"].tolist()
        m = len(seq)
        n1 = seq.count("Big")
        n2 = seq.count("Small")
        if m < 2 or n1 == 0 or n2 == 0:
            continue
        seg_runs = 1 + sum(seq[i] != seq[i - 1] for i in range(1, m))
        seg_mean = 1.0 + (2.0 * n1 * n2) / m
        seg_var = (2.0 * n1 * n2 * (2.0 * n1 * n2 - m)) / (m * m * (m - 1.0))
        if seg_var <= 0.0:
            continue
        total_runs += seg_runs
        total_mean += seg_mean
        total_var += seg_var
        used_n += m
        segments_used += 1

    excluded_gaps = max(0, len(blocks) - 1)
    if segments_used == 0 or total_var <= 0.0:
        return {
            "n": total_n,
            "effective_n": used_n,
            "runs": None,
            "z_score": None,
            "p_value": None,
            "contiguous_segments": len(blocks),
            "n_segments_used": segments_used,
            "excluded_cross_gap_transitions": excluded_gaps,
            "note": "At least one contiguous segment containing both Big and Small observations is required.",
        }

    z = (total_runs - total_mean) / math.sqrt(total_var)
    p = float(2.0 * stats.norm.sf(abs(z)))
    return {
        "n": total_n,
        "effective_n": used_n,
        "runs": int(total_runs),
        "expected_runs": float(total_mean),
        "z_score": float(z),
        "p_value": p,
        "contiguous_segments": len(blocks),
        "n_segments_used": segments_used,
        "excluded_cross_gap_transitions": excluded_gaps,
        "note": "Contiguity-aware pooled Wald-Wolfowitz runs test (outage and channel boundaries break runs).",
    }


def transition_analysis(
    frame: pd.DataFrame,
    n_perm: int = 200,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Contiguity-aware 10x10 digit transition matrix with Cochran check, Cramer's V, and permutation p."""
    if frame is None or frame.empty or "number" not in frame.columns:
        empty_mat = pd.DataFrame(np.zeros((10, 10), dtype=int), index=range(10), columns=range(10))
        return empty_mat, {
            "transitions": 0, "statistic": None, "p_value": None, "df": None,
            "cramers_v": None, "cochran_adequate": False, "contiguous_segments": 0,
            "note": "No transitions available.",
        }

    blocks = split_contiguous_blocks(frame, min_len=2)
    matrix = np.zeros((10, 10), dtype=int)
    seg_arrays: list[np.ndarray] = []

    for seg in blocks:
        nums = seg["number"].dropna().astype(int).to_numpy()
        nums = nums[(nums >= 0) & (nums <= 9)]
        if len(nums) < 2:
            continue
        seg_arrays.append(nums)
        idx = nums[:-1] * 10 + nums[1:]
        matrix += np.bincount(idx, minlength=100).reshape(10, 10)

    matrix_frame = pd.DataFrame(matrix, index=range(10), columns=range(10))
    total_trans = int(matrix.sum())
    nonzero_rows = matrix.sum(axis=1) > 0
    nonzero_cols = matrix.sum(axis=0) > 0
    reduced = matrix[np.ix_(nonzero_rows, nonzero_cols)]

    if reduced.size and reduced.shape[0] > 1 and reduced.shape[1] > 1 and total_trans > 0:
        chi = stats.chi2_contingency(reduced, correction=False)
        cochran = _cochran_check(chi.expected_freq)
        k_dim = max(1, min(reduced.shape[0], reduced.shape[1]) - 1)
        cramers_v = float(math.sqrt(max(0.0, float(chi.statistic)) / (total_trans * k_dim)))

        # Seeded permutation test shuffling digits independently within each contiguous block
        perm_p: float | None = None
        if n_perm > 0 and total_trans >= 20:
            rng = np.random.default_rng(seed)
            obs_stat = float(chi.statistic)
            exceed = 0
            for _ in range(n_perm):
                pmat = np.zeros((10, 10), dtype=np.int64)
                for arr in seg_arrays:
                    shuf = rng.permutation(arr)
                    pmat += np.bincount(shuf[:-1] * 10 + shuf[1:], minlength=100).reshape(10, 10)
                r_mask = pmat.sum(axis=1) > 0
                c_mask = pmat.sum(axis=0) > 0
                if int(r_mask.sum()) > 1 and int(c_mask.sum()) > 1:
                    sub = pmat[np.ix_(r_mask, c_mask)].astype(np.float64)
                    rs = sub.sum(axis=1, keepdims=True)
                    cs = sub.sum(axis=0, keepdims=True)
                    exp = (rs @ cs) / float(sub.sum())
                    p_chi = float(np.sum((sub - exp) ** 2 / exp))
                    if p_chi >= obs_stat - 1e-12:
                        exceed += 1
            perm_p = float((exceed + 1) / (n_perm + 1))

        note = "Contiguity-aware Markov(1) transition independence test."
        if not cochran["cochran_adequate"]:
            note += (
                f" Sparse contingency table (min E={cochran['min_expected']:.2f}, "
                f"{cochran['pct_ge_5']:.1%} cells >= 5 < 80%); interpret via permutation p-value."
            )
        result: dict[str, Any] = {
            "transitions": total_trans,
            "statistic": float(chi.statistic),
            "p_value": float(chi.pvalue),
            "p_value_permutation": perm_p,
            "df": int(chi.dof),
            "cramers_v": cramers_v,
            "cochran_adequate": cochran["cochran_adequate"],
            "min_expected_cell": cochran["min_expected"],
            "pct_cells_ge_5": cochran["pct_ge_5"],
            "contiguous_segments": len(blocks),
            "note": note,
        }
    else:
        result = {
            "transitions": total_trans,
            "statistic": None,
            "p_value": None,
            "p_value_permutation": None,
            "df": None,
            "cramers_v": None,
            "cochran_adequate": False,
            "min_expected_cell": 0.0,
            "pct_cells_ge_5": 0.0,
            "contiguous_segments": len(blocks),
            "note": "Insufficient contiguous transitions for an independence test.",
        }
    return matrix_frame, result


def temporal_stability(frame: pd.DataFrame, chunks: int = 5) -> pd.DataFrame:
    """Partition records into chronological chunks and compute per-digit counts and shares."""
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["segment", "number", "count", "share"])
    n = len(frame)
    k = max(1, min(chunks, n))
    indices = np.array_split(np.arange(n), k)
    reset = frame.reset_index(drop=True)
    records = []
    for i, idx_arr in enumerate(indices, start=1):
        piece = reset.iloc[idx_arr]
        counts = piece["number"].value_counts().reindex(range(10), fill_value=0)
        for digit, count in counts.items():
            records.append({
                "segment": f"Segment {i}",
                "number": int(digit),
                "count": int(count),
                "share": float(count / len(piece)) if len(piece) else 0.0,
            })
    return pd.DataFrame(records)


def temporal_homogeneity_test(frame: pd.DataFrame, chunks: int = 5) -> dict[str, Any]:
    """Chi-square homogeneity test of digit distribution across chronological segments."""
    if frame is None or len(frame) < 20:
        return {
            "statistic": None, "p_value": None, "df": None, "cramers_v": None,
            "cochran_adequate": False, "chunks": 0, "n": len(frame) if frame is not None else 0,
            "null": "Digit distribution is stationary across chronological chunks",
        }
    temp = temporal_stability(frame, chunks=chunks)
    pivot = temp.pivot(index="segment", columns="number", values="count").fillna(0).to_numpy()
    nonzero_cols = pivot.sum(axis=0) > 0
    reduced = pivot[:, nonzero_cols]
    n = int(pivot.sum())
    if reduced.shape[0] < 2 or reduced.shape[1] < 2 or n == 0:
        return {
            "statistic": None, "p_value": None, "df": None, "cramers_v": None,
            "cochran_adequate": False, "chunks": reduced.shape[0], "n": n,
            "null": "Digit distribution is stationary across chronological chunks",
        }
    chi = stats.chi2_contingency(reduced, correction=False)
    cochran = _cochran_check(chi.expected_freq)
    k_dim = max(1, min(reduced.shape[0], reduced.shape[1]) - 1)
    cramers_v = float(math.sqrt(max(0.0, float(chi.statistic)) / (n * k_dim)))
    return {
        "statistic": float(chi.statistic),
        "p_value": float(chi.pvalue),
        "df": int(chi.dof),
        "cramers_v": cramers_v,
        "cochran_adequate": cochran["cochran_adequate"],
        "min_expected_cell": cochran["min_expected"],
        "chunks": int(reduced.shape[0]),
        "n": n,
        "null": "Digit distribution is stationary across chronological chunks",
    }


def entropy_summary(frame: pd.DataFrame) -> dict[str, Any]:
    """Compute Shannon entropy H_2(X) on digits 0-9 against log2(10) maximum."""
    max_h = math.log2(10.0)
    if frame is None or frame.empty or "number" not in frame.columns:
        return {"observed_entropy": None, "theoretical_maximum": round(max_h, 4), "normalized_entropy": None, "n": 0}
    nums = frame["number"].dropna().astype(int)
    n = len(nums)
    if n == 0:
        return {"observed_entropy": None, "theoretical_maximum": round(max_h, 4), "normalized_entropy": None, "n": 0}
    probs = nums.value_counts(normalize=True).to_numpy(dtype=float)
    probs = probs[probs > 0]
    h_val = float(-np.sum(probs * np.log2(probs)))
    return {
        "observed_entropy": round(h_val, 4),
        "theoretical_maximum": round(max_h, 4),
        "normalized_entropy": round(h_val / max_h, 4) if max_h > 0 else None,
        "n": int(n),
    }


def _compile_multiple_testing(results: dict[str, Any]) -> dict[str, Any]:
    """Apply Holm-Bonferroni (FWER) and Benjamini-Hochberg (FDR) across confirmatory null tests."""
    family = [
        ("Digit uniformity (chi-square)", results["number_test"].get("p_value")),
        ("Big/Small symmetry (exact binomial)", results["big_small_test"].get("p_value")),
        ("Joint colour partition (chi-square)", results["colour_test"].get("p_value")),
        ("Big/Small serial runs (contiguous)", results["runs_test"].get("p_value")),
        (
            "Transition independence (contiguous)",
            results["transition_test"].get("p_value_permutation")
            if results["transition_test"].get("p_value_permutation") is not None
            else results["transition_test"].get("p_value"),
        ),
        ("Temporal homogeneity (chunks)", results["temporal_test"].get("p_value")),
    ]
    valid = [(name, float(p)) for name, p in family if p is not None and math.isfinite(float(p))]
    if not valid:
        return {"n_tests": 0, "tests": []}
    names, raw_ps = zip(*valid)
    holm_ps = holm_correction(list(raw_ps))
    bh_ps = benjamini_hochberg(list(raw_ps))
    rows = []
    for name, rp, hp, bp in zip(names, raw_ps, holm_ps, bh_ps):
        rows.append({
            "hypothesis": name,
            "p_raw": round(float(rp), 6),
            "p_holm_fwer": round(float(hp), 6),
            "p_bh_fdr": round(float(bp), 6),
            "reject_fdr_05": bool(bp < 0.05),
            "reject_fwer_05": bool(hp < 0.05),
        })
    return {
        "n_tests": len(rows),
        "any_fdr_significant": any(r["reject_fdr_05"] for r in rows),
        "any_fwer_significant": any(r["reject_fwer_05"] for r in rows),
        "tests": rows,
    }


def run_full_analysis(frame: pd.DataFrame) -> dict[str, Any]:
    """Run core retrospective statistical diagnostics with contiguity masking and multiplicity control."""
    number_table, number_test = number_distribution(frame)
    bs_table, bs_test = big_small_analysis(frame)
    colour_table = colour_analysis(frame)
    colour_test = colour_joint_test(frame)
    runs = runs_test(frame)
    transitions, transition_test = transition_analysis(frame)
    temporal = temporal_stability(frame)
    temporal_test = temporal_homogeneity_test(frame)
    entropy_info = entropy_summary(frame)

    out: dict[str, Any] = {
        "number_table": number_table,
        "number_test": number_test,
        "big_small_table": bs_table,
        "big_small_test": bs_test,
        "colour_table": colour_table,
        "colour_test": colour_test,
        "runs_test": runs,
        "transition_matrix": transitions,
        "transition_test": transition_test,
        "temporal_table": temporal,
        "temporal_test": temporal_test,
        "entropy_analysis": entropy_info,
        "disclaimer": (
            "These are retrospective statistical diagnostics, not forecasts or betting recommendations. "
            "A small p-value does not establish a persistent causal mechanism or predict future outcomes."
        ),
    }
    out["multiple_testing"] = _compile_multiple_testing(out)
    return out
