"""Omission and Trend Analysis for WinGo 30S.

Computes chronological omission matrices, gap distributions, and road maps
matching the visual analytics found on YaarWin's official 'Chart' interface,
grounded in formal statistical gap analysis and geometric distribution models.

DISCLAIMER:
All omission metrics are descriptive summaries of historical occurrences.
Under an independent uniform random process, past omissions do NOT increase
or decrease the probability of any digit appearing in future rounds (Gambler's Fallacy).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from core.temporal import order_records_chronologically, yaarwin_period_distance


def compute_omission_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute chronological omission counts for digits 0-9 across rounds.

    For each round, an omission value is 0 if the digit appeared, or
    increments by 1 from the previous round if it did not.

    Args:
        frame: DataFrame containing at least 'period' and 'number'.

    Returns:
        pd.DataFrame with 'period', 'number', 'big_small', 'colors',
        and columns '0' through '9' containing integer omission counts.
    """
    from core.validation import _sort_key_for_period

    cols = ["period", "number", "big_small", "colors"] + [str(d) for d in range(10)]
    if frame is None or frame.empty or "number" not in frame.columns:
        return pd.DataFrame(columns=cols)

    work = frame.copy()
    work["number"] = pd.to_numeric(work["number"], errors="coerce")
    work = work.loc[work["number"].notna() & (work["number"] >= 0) & (work["number"] <= 9)].reset_index(drop=True)
    if work.empty:
        return pd.DataFrame(columns=cols)
    if "period" not in work.columns:
        work["period"] = [str(i) for i in range(len(work))]
    work["_sort_key"] = [_sort_key_for_period(p) for p in work["period"].tolist()]
    if "channel_id" in work.columns:
        sorted_df = work.sort_values(["channel_id", "_sort_key"], kind="stable").reset_index(drop=True)
    else:
        sorted_df = work.sort_values("_sort_key", kind="stable").reset_index(drop=True)
    sorted_df = sorted_df.drop(columns=["_sort_key"], errors="ignore")
    n_rows = len(sorted_df)

    # Determine contiguity breaks so outage gaps reset omission counters cleanly
    contig_breaks = np.zeros(n_rows, dtype=bool)
    if "is_contiguous_prev" in sorted_df.columns:
        contig_breaks = ~sorted_df["is_contiguous_prev"].fillna(True).astype(bool).to_numpy()
        contig_breaks[0] = False
    elif n_rows >= 2:
        chs = sorted_df["channel_id"].astype(str).tolist() if "channel_id" in sorted_df.columns else ["default"] * n_rows
        periods_list = sorted_df["period"].astype(str).tolist()
        for i in range(1, n_rows):
            if chs[i] != chs[i - 1]:
                contig_breaks[i] = True
            else:
                dist = yaarwin_period_distance(periods_list[i - 1], periods_list[i])
                if dist is None or dist != 1:
                    contig_breaks[i] = True

    omissions = np.zeros((n_rows, 10), dtype=int)
    current_counts = np.zeros(10, dtype=int)
    numbers = sorted_df["number"].astype(int).to_numpy()

    for i in range(n_rows):
        if contig_breaks[i]:
            current_counts[:] = 0
        hit = numbers[i]
        for d in range(10):
            if d == hit:
                current_counts[d] = 0
                omissions[i, d] = 0
            else:
                current_counts[d] += 1
                omissions[i, d] = current_counts[d]

    # Build result frame
    result = pd.DataFrame()
    result["period"] = sorted_df["period"].astype(str)
    result["number"] = numbers
    if "big_small" in sorted_df.columns:
        result["big_small"] = sorted_df["big_small"]
    if "colors" in sorted_df.columns:
        result["colors"] = sorted_df["colors"]

    for d in range(10):
        result[str(d)] = omissions[:, d]

    return result


def compute_omission_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute contiguity-aware omission summary statistics for digits 0-9.

    For each digit:
    - total_hits: Observed count
    - hit_rate: Observed percentage
    - current_omission: Rounds since last hit
    - max_omission: Longest observed or right-censored run without hit
    - avg_omission: Censoring-unbiased Total-Time-on-Test MLE waiting time
      ((total_rounds - hits) / hits) avoiding left/right-censoring truncation bias
    - completed_gap_mean: Uncensored mean of strictly inter-hit intervals
    - expected_avg: Theoretical expected waiting gap (9.0 under Geometric(0.1))
    - chi2_p_value: Grouped discrete Geometric(0.1) chi-square test on uncensored inter-hit gaps
    """
    expected_cols = [
        "digit", "total_hits", "hit_rate", "current_omission",
        "max_omission", "avg_omission", "completed_gap_mean",
        "expected_avg", "chi2_p_value", "zero_hit_null_prob",
    ]
    if frame is None or frame.empty or "number" not in frame.columns:
        return pd.DataFrame(columns=expected_cols)

    from core.temporal import split_contiguous_blocks

    blocks = split_contiguous_blocks(frame, min_len=1)
    if not blocks:
        return pd.DataFrame(columns=expected_cols)

    seg_arrays = []
    for seg in blocks:
        s_num = pd.to_numeric(seg["number"], errors="coerce").dropna().astype(int)
        s_num = s_num[(s_num >= 0) & (s_num <= 9)]
        if not s_num.empty:
            seg_arrays.append(s_num.to_numpy())
    total_rounds = int(sum(len(arr) for arr in seg_arrays))
    if total_rounds == 0:
        return pd.DataFrame(columns=expected_cols)

    rows: list[dict[str, Any]] = []
    latest_arr = seg_arrays[-1]

    for d in range(10):
        hits = 0
        completed_gaps: list[int] = []
        observed_runs: list[int] = []
        for arr in seg_arrays:
            indices = np.where(arr == d)[0]
            hits += len(indices)
            if len(indices) == 0:
                observed_runs.append(len(arr))
            else:
                # Left-censored initial run is tracked for max_omission ONLY, never mixed into uncensored inter-hit gaps
                observed_runs.append(int(indices[0]))
                for k in range(1, len(indices)):
                    g = int(indices[k] - indices[k - 1] - 1)
                    completed_gaps.append(g)
                    observed_runs.append(g)
                observed_runs.append(int(len(arr) - 1 - indices[-1]))

        latest_indices = np.where(latest_arr == d)[0]
        current_om = int(len(latest_arr) - 1 - latest_indices[-1]) if len(latest_indices) > 0 else int(len(latest_arr))
        hit_rate = hits / total_rounds
        zero_hit_null_prob = round((0.9 ** total_rounds), 6)

        if hits == 0:
            max_om = max(len(arr) for arr in seg_arrays)
            avg_om = float(total_rounds)
            completed_mean: float | None = None
            chi2_p: float | None = None
        else:
            max_om = max(observed_runs) if observed_runs else current_om
            # Unbiased TTT / Kaplan-Meier survival MLE: total non-hit waiting rounds / total observed hits
            avg_om = float((total_rounds - hits) / hits)
            completed_mean = round(float(np.mean(completed_gaps)), 2) if completed_gaps else None

            chi2_p = None
            if len(completed_gaps) >= 15:
                gap_arr = np.asarray(completed_gaps, dtype=int)
                n_g = len(gap_arr)
                p_null = 0.10
                bin_obs: list[float] = []
                bin_exp: list[float] = []
                cur_obs = 0.0
                cur_exp = 0.0
                cum_prob = 0.0
                k_cut = 45
                for k in range(0, k_cut):
                    pk = p_null * ((1.0 - p_null) ** k)
                    cum_prob += pk
                    cur_obs += float(np.sum(gap_arr == k))
                    cur_exp += n_g * pk
                    if cur_exp >= 5.0:
                        bin_obs.append(cur_obs)
                        bin_exp.append(cur_exp)
                        cur_obs = 0.0
                        cur_exp = 0.0
                    if n_g * max(0.0, 1.0 - cum_prob) < 5.0:
                        k_cut = k + 1
                        break
                rem_obs = float(np.sum(gap_arr >= k_cut)) + cur_obs
                rem_exp = cur_exp + n_g * max(0.0, 1.0 - cum_prob)
                if rem_exp >= 5.0:
                    bin_obs.append(rem_obs)
                    bin_exp.append(rem_exp)
                elif bin_exp:
                    bin_obs[-1] += rem_obs
                    bin_exp[-1] += rem_exp
                if len(bin_exp) >= 2:
                    _, p_res = stats.chisquare(np.asarray(bin_obs), f_exp=np.asarray(bin_exp))
                    chi2_p = round(float(p_res), 4)

        rows.append({
            "digit": d,
            "total_hits": hits,
            "hit_rate": hit_rate,
            "current_omission": current_om,
            "max_omission": int(max_om),
            "avg_omission": round(avg_om, 2),
            "completed_gap_mean": completed_mean,
            "expected_avg": 9.0,
            "chi2_p_value": chi2_p,
            "zero_hit_null_prob": zero_hit_null_prob,
        })

    return pd.DataFrame(rows)


def compute_bead_road(frame: pd.DataFrame, max_cols: int = 40, max_rows: int = 6) -> list[list[dict[str, Any] | None]]:
    """Compute the authentic bead road grid (Big / Small) over the latest draws.

    Orders records canonically via ``order_records_chronologically``, isolates the active
    channel if multiple channels exist, builds dragon-tail streak columns, and returns the
    most recent ``max_cols`` columns so latest draws are never truncated by old history.
    """
    if frame.empty or "big_small" not in frame.columns or max_cols <= 0 or max_rows <= 0:
        return [[None for _ in range(max_cols)] for _ in range(max_rows)]

    ordered, _, _ = order_records_chronologically(frame)
    if "channel_id" in ordered.columns and ordered["channel_id"].nunique(dropna=False) > 1:
        latest_ch = ordered["channel_id"].iloc[-1]
        ordered = ordered[ordered["channel_id"] == latest_ch].reset_index(drop=True)

    tail_limit = (max_cols + 1) * max_rows * 2
    if len(ordered) > tail_limit:
        ordered = ordered.iloc[-tail_limit:].reset_index(drop=True)

    cols_to_read = ["period", "number", "big_small"]
    if "colors" in ordered.columns:
        cols_to_read.append("colors")
    elif "colour" in ordered.columns:
        cols_to_read.append("colour")
    items = ordered[cols_to_read].to_dict(orient="records")

    columns: list[list[dict[str, Any] | None]] = []

    def _ensure_col(c_idx: int) -> None:
        while len(columns) <= c_idx:
            columns.append([None for _ in range(max_rows)])

    col = 0
    row = 0
    prev_bs: str | None = None

    for it in items:
        if "colors" not in it:
            it["colors"] = it.get("colour", "")
        bs = str(it.get("big_small", ""))
        if not bs:
            continue

        if prev_bs is None:
            _ensure_col(col)
            columns[col][row] = it
            prev_bs = bs
        elif bs == prev_bs:
            if row + 1 < max_rows and columns[col][row + 1] is None:
                row += 1
            else:
                col += 1
            _ensure_col(col)
            columns[col][row] = it
        else:
            col += 1
            row = 0
            _ensure_col(col)
            columns[col][row] = it
            prev_bs = bs

    grid: list[list[dict[str, Any] | None]] = [[None for _ in range(max_cols)] for _ in range(max_rows)]
    recent_cols = columns[-max_cols:]
    for c_idx, col_cells in enumerate(recent_cols):
        for r_idx in range(max_rows):
            grid[r_idx][c_idx] = col_cells[r_idx]
    return grid
