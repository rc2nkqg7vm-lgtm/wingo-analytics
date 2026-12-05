"""Holdout-based chronological validation for temporal stability checks.

All results are retrospective diagnostics. No finding here establishes
that a historical pattern will persist into future data.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from core.temporal import order_records_chronologically


def chronological_split(
    df: pd.DataFrame, train_fraction: float = 0.7
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split *df* into earlier (train) and later (holdout) partitions per channel chronologically.

    Always sorts chronologically using ``core.temporal.order_records_chronologically``
    and splits each ``channel_id`` partition independently so multi-channel datasets do not
    allocate one channel wholly to train and another to holdout.
    """
    if df is None or df.empty:
        empty = df.copy() if df is not None else pd.DataFrame()
        return empty.copy(), empty.iloc[0:0].copy()

    ordered, _, _ = order_records_chronologically(df)
    if len(ordered) < 2:
        return ordered.copy(), ordered.iloc[0:0].copy()

    if "channel_id" not in ordered.columns or ordered["channel_id"].nunique(dropna=False) <= 1:
        split_idx = int(len(ordered) * train_fraction)
        split_idx = max(1, min(split_idx, len(ordered) - 1))
        return ordered.iloc[:split_idx].copy(), ordered.iloc[split_idx:].copy()

    train_parts: list[pd.DataFrame] = []
    holdout_parts: list[pd.DataFrame] = []
    for _, grp in ordered.groupby("channel_id", sort=False, dropna=False):
        if len(grp) < 2:
            train_parts.append(grp.copy())
            continue
        split_idx = max(1, min(int(len(grp) * train_fraction), len(grp) - 1))
        train_parts.append(grp.iloc[:split_idx].copy())
        holdout_parts.append(grp.iloc[split_idx:].copy())

    train_df = pd.concat(train_parts, ignore_index=True) if train_parts else ordered.iloc[0:0].copy()
    holdout_df = pd.concat(holdout_parts, ignore_index=True) if holdout_parts else ordered.iloc[0:0].copy()
    return train_df, holdout_df


def compare_digit_distributions(
    train: pd.DataFrame, holdout: pd.DataFrame
) -> dict[str, Any]:
    """Compare digit distributions between two chronological partitions.

    Uses a two-sample chi-square test. A significant difference indicates
    the digit distribution shifted between partitions, but does not
    establish a predictable trend.

    Returns
    -------
    dict with keys: train_counts, holdout_counts, statistic, p_value, note
    """
    if train is None or holdout is None or train.empty or holdout.empty or "number" not in train.columns or "number" not in holdout.columns:
        return {
            "train_counts": None,
            "holdout_counts": None,
            "statistic": None,
            "p_value": None,
            "note": "Insufficient data for partition comparison.",
        }
    train_counts = train["number"].value_counts().reindex(range(10), fill_value=0).values
    holdout_counts = holdout["number"].value_counts().reindex(range(10), fill_value=0).values

    # Scale expected to holdout size based on train proportions
    train_total = train_counts.sum()
    holdout_total = holdout_counts.sum()
    if train_total == 0 or holdout_total == 0:
        return {
            "train_counts": train_counts.tolist(),
            "holdout_counts": holdout_counts.tolist(),
            "statistic": None,
            "p_value": None,
            "note": "One partition is empty.",
        }

    expected_cols = np.vstack([train_counts, holdout_counts])
    nonzero_cols = expected_cols.sum(axis=0) > 0
    reduced = expected_cols[:, nonzero_cols]
    if reduced.shape[1] < 2:
        return {
            "train_n": int(train_total),
            "holdout_n": int(holdout_total),
            "train_counts": train_counts.tolist(),
            "holdout_counts": holdout_counts.tolist(),
            "statistic": None,
            "p_value": None,
            "df": 0,
            "note": "Insufficient distinct categories for two-sample homogeneity test.",
        }

    chi_res = stats.chi2_contingency(reduced, correction=False)
    chi2_stat = float(chi_res.statistic)
    df_val = int(chi_res.dof)
    p_value = float(chi_res.pvalue)
    exp_arr = chi_res.expected_freq
    cochran_ok = bool(np.min(exp_arr) >= 1.0 and np.mean(exp_arr >= 5.0) >= 0.80)

    return {
        "train_n": int(train_total),
        "holdout_n": int(holdout_total),
        "train_counts": train_counts.tolist(),
        "holdout_counts": holdout_counts.tolist(),
        "statistic": chi2_stat,
        "p_value": p_value,
        "df": df_val,
        "cochran_adequate": cochran_ok,
        "note": (
            "Two-sample chi-square homogeneity test comparing train vs. holdout digit counts. "
            "A small p-value indicates distributional shift between epochs, not a predictable pattern."
        ),
    }


def compare_big_small_rates(
    train: pd.DataFrame, holdout: pd.DataFrame
) -> dict[str, Any]:
    """Compare Big/Small rates between chronological partitions.

    Uses a two-proportion z-test.
    """
    if train is None or holdout is None or train.empty or holdout.empty or "big_small" not in train.columns or "big_small" not in holdout.columns:
        return {
            "train_big_rate": None,
            "holdout_big_rate": None,
            "z_score": None,
            "p_value": None,
            "note": "Insufficient data in one or both partitions.",
        }
    train_bs = train["big_small"].dropna()
    holdout_bs = holdout["big_small"].dropna()

    if len(train_bs) < 2 or len(holdout_bs) < 2:
        return {
            "train_big_rate": None,
            "holdout_big_rate": None,
            "z_score": None,
            "p_value": None,
            "note": "Insufficient data in one or both partitions.",
        }

    n1 = len(train_bs)
    n2 = len(holdout_bs)
    p1 = (train_bs == "Big").sum() / n1
    p2 = (holdout_bs == "Big").sum() / n2
    p_pool = ((train_bs == "Big").sum() + (holdout_bs == "Big").sum()) / (n1 + n2)

    if p_pool == 0 or p_pool == 1:
        return {
            "train_big_rate": float(p1),
            "holdout_big_rate": float(p2),
            "z_score": None,
            "p_value": None,
            "note": "No variation in Big/Small across partitions.",
        }

    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    z = (p1 - p2) / se
    p_value = float(2 * stats.norm.sf(abs(z)))

    return {
        "train_n": n1,
        "holdout_n": n2,
        "train_big_rate": float(p1),
        "holdout_big_rate": float(p2),
        "z_score": float(z),
        "p_value": p_value,
        "note": "Two-proportion z-test comparing Big rates across partitions.",
    }


def run_holdout_evaluation(
    df: pd.DataFrame, train_fraction: float = 0.7
) -> dict[str, Any]:
    """Run a complete holdout evaluation.

    Splits data chronologically per channel and compares distributions between
    the earlier (train) and later (holdout) partitions.
    """
    train, holdout = chronological_split(df, train_fraction)
    channels = (
        sorted(df["channel_id"].astype(str).unique().tolist())
        if df is not None and not df.empty and "channel_id" in df.columns
        else ["default"]
    )
    per_channel: dict[str, Any] = {}
    if len(channels) > 1 and df is not None and not df.empty:
        for ch in channels:
            ch_df = df[df["channel_id"].astype(str) == ch]
            ch_tr, ch_ho = chronological_split(ch_df, train_fraction)
            per_channel[ch] = {
                "train_size": len(ch_tr),
                "holdout_size": len(ch_ho),
                "digit_comparison": compare_digit_distributions(ch_tr, ch_ho),
                "big_small_comparison": compare_big_small_rates(ch_tr, ch_ho),
            }

    return {
        "train_size": len(train),
        "holdout_size": len(holdout),
        "channels": channels,
        "per_channel": per_channel if per_channel else None,
        "digit_comparison": compare_digit_distributions(train, holdout),
        "big_small_comparison": compare_big_small_rates(train, holdout),
        "disclaimer": (
            "Holdout evaluation compares earlier and later data partitions. "
            "Stability does not guarantee future consistency; instability does "
            "not guarantee future deviation."
        ),
    }
