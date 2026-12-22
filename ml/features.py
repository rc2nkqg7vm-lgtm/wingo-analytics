"""Strictly causal, gap-aware feature engineering for WinGo historical draws."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from analytics.gpu_models import DEFAULT_SEQ_LEN, build_causal_sequence_windows
from core.config import COLOURS_BY_NUMBER
from core.temporal import annotate_contiguity, order_records_chronologically

FEATURE_LABELS_HUMAN: dict[str, str] = {
    "lag_1_num": "Prev Digit (t-1)",
    "lag_2_num": "Lag-2 Digit (t-2)",
    "lag_3_num": "Lag-3 Digit (t-3)",
    "lag_4_num": "Lag-4 Digit (t-4)",
    "lag_5_num": "Lag-5 Digit (t-5)",
    "lag_1_bs": "Prev Size Big=1 (t-1)",
    "lag_2_bs": "Lag-2 Size Big=1 (t-2)",
    "lag_3_bs": "Lag-3 Size Big=1 (t-3)",
    "lag_1_green": "Prev Colour Green (t-1)",
    "lag_1_violet": "Prev Colour Violet (t-1)",
    "lag_1_parity": "Prev Parity Odd=1 (t-1)",
    "delta_lag1_lag2": "Digit Step Delta (t-1 - t-2)",
    "bs_streak_len": "Signed Big/Small Streak Length",
    "color_streak_len": "Signed Colour Streak Length",
    "alternation_rate_10": "Alternation Rate (W=10)",
    "alternation_rate_20": "Alternation Rate (W=20)",
    "roll_big_ratio_10": "Trailing Big Ratio (W=10)",
    "roll_big_ratio_25": "Trailing Big Ratio (W=25)",
    "roll_big_ratio_50": "Trailing Big Ratio (W=50)",
    "roll_mean_digit_10": "Trailing Mean Digit (W=10)",
    "roll_std_digit_10": "Trailing Std Digit (W=10)",
    "roll_mean_digit_25": "Trailing Mean Digit (W=25)",
    "roll_green_ratio_10": "Trailing Green Ratio (W=10)",
    "roll_violet_ratio_20": "Trailing Violet Ratio (W=20)",
    "roll_entropy_20": "Trailing Shannon Entropy (W=20)",
    "omission_big": "Current Big Omission Gap",
    "omission_small": "Current Small Omission Gap",
    "omission_violet": "Current Violet Omission Gap",
    "max_digit_omission": "Max Digit Omission Gap",
    "ewma_digit_5": "EWMA Digit (span=5)",
    "ewma_bs_3": "EWMA Big/Small (span=3)",
    "ewma_bs_12": "EWMA Big/Small (span=12)",
    "ewma_bs_cross": "EWMA Crossover (3-12)",
    "bs_z_dev_25": "Big Ratio Z-Deviation (W=25)",
    "fft_dom_power_32": "FFT Dominant Power Ratio (W=32)",
    "fft_spectral_flatness_32": "FFT Spectral Flatness (W=32)",
}


def build_causal_feature_matrix(
    frame: pd.DataFrame,
    *,
    warmup: int = 50,
    seq_len: int = DEFAULT_SEQ_LEN,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Construct strictly causal tabular + sequential features up to ``t - 1`` per target ``t``.

    Resets streaks, conditional Markov counters, and lag masks whenever ``annotate_contiguity``
    detects a missing-period outage or channel boundary break.
    """
    if frame is None or frame.empty:
        empty = pd.DataFrame()
        return empty, pd.Series(dtype=int), pd.Series(dtype=int), pd.Series(dtype=str), pd.Series(dtype=str)

    ordered, _, _ = order_records_chronologically(frame)
    if "number" not in ordered.columns:
        empty = pd.DataFrame()
        return empty, pd.Series(dtype=int), pd.Series(dtype=int), pd.Series(dtype=str), pd.Series(dtype=str)
    num_coerced = pd.to_numeric(ordered["number"], errors="coerce")
    valid_mask = num_coerced.notna() & (num_coerced % 1 == 0) & num_coerced.between(0, 9)
    ordered = ordered.loc[valid_mask].copy().reset_index(drop=True)
    n = len(ordered)
    if n == 0:
        empty = pd.DataFrame()
        return empty, pd.Series(dtype=int), pd.Series(dtype=int), pd.Series(dtype=str), pd.Series(dtype=str)
    if n <= warmup + 5:
        warmup = max(5, min(20, n // 4))

    _, is_contig_step, _, _ = annotate_contiguity(ordered)
    nums = pd.to_numeric(ordered["number"], errors="coerce").astype(int).to_numpy().clip(0, 9)
    bs = (nums >= 5).astype(int)
    parity = (nums % 2).astype(float)
    periods_raw = ordered["period"].astype(str) if "period" in ordered.columns else pd.Series([str(i) for i in range(n)])
    # Derive stable cyclic positional index from actual period draw slot (prevents train-serve skew across slice lengths)
    seq_idx = np.arange(n, dtype=float)
    if "period" in ordered.columns:
        try:
            from core.temporal import parse_yaarwin_period

            derived = np.empty(n, dtype=float)
            all_parsed = True
            for i_p, p_val in enumerate(periods_raw):
                parsed = parse_yaarwin_period(str(p_val))
                if parsed is None:
                    # Try trailing 4 digits for numeric period IDs
                    digits = "".join(ch for ch in str(p_val) if ch.isdigit())
                    if len(digits) >= 4:
                        derived[i_p] = float(int(digits[-4:]) - 1)
                    else:
                        all_parsed = False
                        break
                else:
                    # parse_yaarwin_period returns (draw_date, series_code, draw_index, daily_max_draws)
                    derived[i_p] = float(parsed[2] - 1) if isinstance(parsed, tuple) else float(parsed.draw_index - 1)
            if all_parsed:
                seq_idx = derived
        except Exception:
            pass

    is_green = np.array([1.0 if "green" in COLOURS_BY_NUMBER.get(int(d), []) else 0.0 for d in nums], dtype=float)
    is_violet = np.array([1.0 if "violet" in COLOURS_BY_NUMBER.get(int(d), []) else 0.0 for d in nums], dtype=float)

    contig_run_before = np.zeros(n, dtype=float)
    bs_streak = np.zeros(n, dtype=float)
    color_streak = np.zeros(n, dtype=float)
    om_big = np.zeros(n, dtype=float)
    om_small = np.zeros(n, dtype=float)
    om_violet = np.zeros(n, dtype=float)
    max_digit_om = np.zeros(n, dtype=float)
    p_cond_bs_1 = np.full(n, 0.5, dtype=float)
    p_cond_bs_2 = np.full(n, 0.5, dtype=float)
    p_cond_bs_3 = np.full(n, 0.5, dtype=float)
    p_cond_bs_4 = np.full(n, 0.5, dtype=float)
    bs_streak_hazard = np.full(n, 0.5, dtype=float)
    gap_since_prev = (~is_contig_step).astype(float)
    gap_since_prev[0] = 0.0

    c_bs1 = np.zeros((2, 2), dtype=float)
    c_bs2 = np.zeros((4, 2), dtype=float)
    c_bs3 = np.zeros((8, 2), dtype=float)
    c_bs4 = np.zeros((16, 2), dtype=float)
    run_break_hist: dict[int, tuple[int, int]] = {}

    channels = ordered["channel_id"].astype(str).tolist() if "channel_id" in ordered.columns else None
    cur_bs_run = 0
    cur_col_run = 0
    cur_contig_streak = 0
    last_big_idx = -1
    last_small_idx = -1
    last_violet_idx = -1
    last_digit_idx = [-1] * 10

    for i in range(n):
        channel_changed = bool(channels is not None and i > 0 and channels[i] != channels[i - 1])
        if i == 0 or not is_contig_step[i] or channel_changed:
            cur_bs_run = 0
            cur_col_run = 0
            cur_contig_streak = 0
            if i > 0 and (not is_contig_step[i] or channel_changed):
                last_big_idx = -1
                last_small_idx = -1
                last_violet_idx = -1
                last_digit_idx = [-1] * 10
            if channel_changed:
                c_bs1.fill(0.0)
                c_bs2.fill(0.0)
                c_bs3.fill(0.0)
                c_bs4.fill(0.0)
                run_break_hist.clear()

        contig_run_before[i] = cur_contig_streak
        bs_streak[i] = float(cur_bs_run)
        color_streak[i] = float(cur_col_run)
        om_big[i] = float(i - 1 - last_big_idx) if last_big_idx >= 0 else float(min(i, cur_contig_streak))
        om_small[i] = float(i - 1 - last_small_idx) if last_small_idx >= 0 else float(min(i, cur_contig_streak))
        om_violet[i] = float(i - 1 - last_violet_idx) if last_violet_idx >= 0 else float(min(i, cur_contig_streak))
        if i > 0 and cur_contig_streak > 0:
            gaps = [i - 1 - last_digit_idx[d] if last_digit_idx[d] >= 0 else cur_contig_streak for d in range(10)]
            max_digit_om[i] = float(max(gaps))

        abs_run = abs(cur_bs_run)
        c_cont, c_brk = run_break_hist.get(abs_run, (1, 1))
        bs_streak_hazard[i] = float(c_brk + 1.0) / float(c_cont + c_brk + 2.0)

        if cur_contig_streak >= 1 and i >= 1:
            idx1 = bs[i - 1]
            p_cond_bs_1[i] = float(c_bs1[idx1, 1] + 2.0) / float(c_bs1[idx1].sum() + 4.0)
        if cur_contig_streak >= 2 and i >= 2:
            idx2 = (bs[i - 2] << 1) | bs[i - 1]
            p_cond_bs_2[i] = float(c_bs2[idx2, 1] + 2.0) / float(c_bs2[idx2].sum() + 4.0)
        if cur_contig_streak >= 3 and i >= 3:
            idx3 = (bs[i - 3] << 2) | (bs[i - 2] << 1) | bs[i - 1]
            p_cond_bs_3[i] = float(c_bs3[idx3, 1] + 2.0) / float(c_bs3[idx3].sum() + 4.0)
        if cur_contig_streak >= 4 and i >= 4:
            idx4 = (bs[i - 4] << 3) | (bs[i - 3] << 2) | (bs[i - 2] << 1) | bs[i - 1]
            p_cond_bs_4[i] = float(c_bs4[idx4, 1] + 2.0) / float(c_bs4[idx4].sum() + 4.0)

        # Update trackers STRICTLY AFTER filling row i features
        if cur_contig_streak >= 1 and i >= 1:
            c_bs1[bs[i - 1], bs[i]] += 1.0
        if cur_contig_streak >= 2 and i >= 2:
            c_bs2[(bs[i - 2] << 1) | bs[i - 1], bs[i]] += 1.0
        if cur_contig_streak >= 3 and i >= 3:
            c_bs3[(bs[i - 3] << 2) | (bs[i - 2] << 1) | bs[i - 1], bs[i]] += 1.0
        if cur_contig_streak >= 4 and i >= 4:
            c_bs4[(bs[i - 4] << 3) | (bs[i - 3] << 2) | (bs[i - 2] << 1) | bs[i - 1], bs[i]] += 1.0

        if i > 0 and is_contig_step[i]:
            same_dir = (cur_bs_run > 0 and bs[i] == 1) or (cur_bs_run < 0 and bs[i] == 0)
            prev_c, prev_b = run_break_hist.get(abs_run, (0, 0))
            run_break_hist[abs_run] = (prev_c + (1 if same_dir else 0), prev_b + (0 if same_dir else 1))

        if bs[i] == 1:
            cur_bs_run = cur_bs_run + 1 if cur_bs_run > 0 else 1
            last_big_idx = i
        else:
            cur_bs_run = cur_bs_run - 1 if cur_bs_run < 0 else -1
            last_small_idx = i

        cur_col_run = (cur_col_run + 1 if cur_col_run > 0 else 1) if is_green[i] == 1.0 else (cur_col_run - 1 if cur_col_run < 0 else -1)
        if is_violet[i] == 1.0:
            last_violet_idx = i
        last_digit_idx[nums[i]] = i
        cur_contig_streak += 1

    s_num = pd.Series(nums, dtype=float)
    s_bs = pd.Series(bs, dtype=float)
    s_green = pd.Series(is_green, dtype=float)
    s_violet = pd.Series(is_violet, dtype=float)
    s_parity = pd.Series(parity, dtype=float)

    lag_1_num = s_num.shift(1).where(contig_run_before >= 1, 4.5)
    lag_2_num = s_num.shift(2).where(contig_run_before >= 2, 4.5)
    lag_3_num = s_num.shift(3).where(contig_run_before >= 3, 4.5)
    lag_4_num = s_num.shift(4).where(contig_run_before >= 4, 4.5)
    lag_5_num = s_num.shift(5).where(contig_run_before >= 5, 4.5)
    lag_1_bs = s_bs.shift(1).where(contig_run_before >= 1, 0.5)
    lag_2_bs = s_bs.shift(2).where(contig_run_before >= 2, 0.5)
    lag_3_bs = s_bs.shift(3).where(contig_run_before >= 3, 0.5)
    lag_1_green = s_green.shift(1).where(contig_run_before >= 1, 0.5)
    lag_1_violet = s_violet.shift(1).where(contig_run_before >= 1, 0.2)
    lag_1_parity = s_parity.shift(1).where(contig_run_before >= 1, 0.5)
    bs_alt = ((s_bs != s_bs.shift(1)) & pd.Series(is_contig_step)).astype(float)

    nums_i = nums.astype(np.int64)
    prev1 = np.roll(nums_i, 1)
    prev2 = np.roll(nums_i, 2)
    c1_ok = contig_run_before >= 1
    c2_ok = contig_run_before >= 2
    lag_1_bit0 = np.where(c1_ok, (prev1 >> 0) & 1, 0.5).astype(float)
    lag_1_bit1 = np.where(c1_ok, (prev1 >> 1) & 1, 0.4).astype(float)
    lag_1_bit2 = np.where(c1_ok, (prev1 >> 2) & 1, 0.4).astype(float)
    lag_1_bit3 = np.where(c1_ok, (prev1 >> 3) & 1, 0.2).astype(float)
    xor_pop = np.array([int(v).bit_count() for v in np.bitwise_xor(prev1, prev2)], dtype=float)
    xor_hamming_1_2 = np.where(c2_ok, xor_pop, 1.8).astype(float)

    roll_entropy = np.full(n, math.log2(10.0), dtype=float)
    if n > 20:
        one_hot = np.zeros((n, 10), dtype=np.int32)
        one_hot[np.arange(n), nums] = 1
        csum = np.vstack([np.zeros((1, 10), dtype=np.int32), np.cumsum(one_hot, axis=0)])
        probs_mat = (csum[20:n] - csum[0 : n - 20]) / 20.0
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(probs_mat > 0, -probs_mat * np.log2(np.maximum(probs_mat, 1e-12)), 0.0)
        roll_entropy[20:] = np.where(contig_run_before[20:] >= 20, terms.sum(axis=1), math.log2(10.0))

    fft_dom_power = np.full(n, 0.1, dtype=float)
    fft_flatness = np.full(n, 0.5, dtype=float)
    if n > 32:
        wins = np.lib.stride_tricks.sliding_window_view(nums[:-1].astype(float), 32)
        centered = wins - wins.mean(axis=1, keepdims=True)
        psd = np.abs(np.fft.rfft(centered, axis=1))[:, 1:] ** 2
        psd_sum = np.maximum(1e-9, psd.sum(axis=1))
        dom_vals = psd.max(axis=1) / psd_sum
        fft_dom_power[32:] = np.where(contig_run_before[32:] >= 32, dom_vals, 0.1)
        geo = np.exp(np.mean(np.log(np.maximum(1e-9, psd)), axis=1))
        arith = np.maximum(1e-9, psd.mean(axis=1))
        flat_vals = np.clip(geo / arith, 0.0, 1.0)
        fft_flatness[32:] = np.where(contig_run_before[32:] >= 32, flat_vals, 0.5)

    day_slot = (seq_idx % 2880.0) / 2880.0
    two_pi_slot = 2.0 * math.pi * day_slot

    feat_dict: dict[str, Any] = {
        "lag_1_num": lag_1_num,
        "lag_2_num": lag_2_num,
        "lag_3_num": lag_3_num,
        "lag_4_num": lag_4_num,
        "lag_5_num": lag_5_num,
        "lag_1_bs": lag_1_bs,
        "lag_2_bs": lag_2_bs,
        "lag_3_bs": lag_3_bs,
        "lag_1_green": lag_1_green,
        "lag_1_violet": lag_1_violet,
        "lag_1_parity": lag_1_parity,
        "delta_lag1_lag2": np.where(contig_run_before >= 2, lag_1_num - lag_2_num, 0.0),
        "bs_streak_len": bs_streak,
        "color_streak_len": color_streak,
        "alternation_rate_10": bs_alt.shift(1).rolling(10).mean(),
        "alternation_rate_20": bs_alt.shift(1).rolling(20).mean(),
        "roll_big_ratio_10": s_bs.shift(1).rolling(10).mean(),
        "roll_big_ratio_25": s_bs.shift(1).rolling(25).mean(),
        "roll_big_ratio_50": s_bs.shift(1).rolling(50).mean(),
        "roll_mean_digit_10": s_num.shift(1).rolling(10).mean(),
        "roll_std_digit_10": s_num.shift(1).rolling(10).std().fillna(0.0),
        "roll_mean_digit_25": s_num.shift(1).rolling(25).mean(),
        "roll_green_ratio_10": s_green.shift(1).rolling(10).mean(),
        "roll_violet_ratio_20": s_violet.shift(1).rolling(20).mean(),
        "roll_entropy_20": roll_entropy,
        "omission_big": om_big,
        "omission_small": om_small,
        "omission_violet": om_violet,
        "max_digit_omission": max_digit_om,
        "ewma_digit_5": s_num.shift(1).ewm(span=5, adjust=False).mean(),
        "seq_mod_10": seq_idx % 10.0,
        "seq_mod_2": seq_idx % 2.0,
        "p_cond_bs_1": p_cond_bs_1,
        "p_cond_bs_2": p_cond_bs_2,
        "p_cond_bs_3": p_cond_bs_3,
        "p_cond_bs_4": p_cond_bs_4,
        "bs_streak_hazard": bs_streak_hazard,
        "alternation_rate_5": bs_alt.shift(1).rolling(5).mean(),
        "ewma_bs_3": s_bs.shift(1).ewm(span=3, adjust=False).mean(),
        "ewma_bs_12": s_bs.shift(1).ewm(span=12, adjust=False).mean(),
        "ewma_bs_cross": (
            s_bs.shift(1).ewm(span=3, adjust=False).mean()
            - s_bs.shift(1).ewm(span=12, adjust=False).mean()
        ),
        "bs_z_dev_25": (s_bs.shift(1).rolling(25).mean() - 0.5) * 10.0,
        "gap_since_prev": gap_since_prev,
        "contig_5": (contig_run_before >= 5).astype(float),
        "lag_1_bit0": lag_1_bit0,
        "lag_1_bit1": lag_1_bit1,
        "lag_1_bit2": lag_1_bit2,
        "lag_1_bit3": lag_1_bit3,
        "lag_1_hamming": lag_1_bit0 + lag_1_bit1 + lag_1_bit2 + lag_1_bit3,
        "xor_hamming_1_2": xor_hamming_1_2,
        "fft_dom_power_32": fft_dom_power,
        "fft_spectral_flatness_32": fft_flatness,
        "fourier_sin_1": np.sin(two_pi_slot),
        "fourier_cos_1": np.cos(two_pi_slot),
        "fourier_sin_2": np.sin(2.0 * two_pi_slot),
        "fourier_cos_2": np.cos(2.0 * two_pi_slot),
        "fourier_sin_4": np.sin(4.0 * two_pi_slot),
        "fourier_cos_4": np.cos(4.0 * two_pi_slot),
        "fourier_sin_8": np.sin(8.0 * two_pi_slot),
        "fourier_cos_8": np.cos(8.0 * two_pi_slot),
        "fourier_sin_24": np.sin(24.0 * two_pi_slot),
        "fourier_cos_24": np.cos(24.0 * two_pi_slot),
        "fourier_sin_48": np.sin(48.0 * two_pi_slot),
        "fourier_cos_48": np.cos(48.0 * two_pi_slot),
    }

    X_full = pd.DataFrame(feat_dict)
    valid_slice = slice(warmup, n)
    X = X_full.iloc[valid_slice].reset_index(drop=True).fillna(0.0)
    X.attrs["is_contiguous_step"] = is_contig_step.astype(np.float32)
    X.attrs["contig_run_len"] = contig_run_before
    X.attrs["nums_full"] = nums
    X.attrs["warmup"] = int(warmup)
    X.attrs["gap_count"] = int(np.sum(~is_contig_step[1:]))
    X.attrs["seq_windows"] = build_causal_sequence_windows(
        nums,
        is_contiguous_step=is_contig_step.astype(np.float32),
        seq_len=seq_len,
        start_idx=warmup,
        include_future_slot=False,
    )

    y_bs = pd.Series(bs[valid_slice], name="target_bs").reset_index(drop=True)
    y_digit = pd.Series(nums[valid_slice], name="target_digit").reset_index(drop=True)
    y_color = pd.Series(
        [
            "violet"
            if "violet" in COLOURS_BY_NUMBER.get(int(d), [])
            else ("green" if "green" in COLOURS_BY_NUMBER.get(int(d), []) else "red")
            for d in nums[valid_slice]
        ],
        name="target_color",
    ).reset_index(drop=True)
    periods = pd.Series(periods_raw.iloc[valid_slice].values, name="period").reset_index(drop=True)
    return X, y_bs, y_digit, y_color, periods
