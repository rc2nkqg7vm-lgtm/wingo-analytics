"""Retrospective Walk-Forward N-Gram Sequence Benchmark (Strictly Non-Actionable).

Evaluates strictly chronological out-of-sample N-gram transitions against
the Uniform Null (10% digits, 50% Big/Small). Deliberately omits next-round
gambling prediction functions per governance boundaries.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import stats

from core.config import COLOURS_BY_NUMBER


def _validate_df(df: pd.DataFrame | None, min_rows: int = 30) -> bool:
    return df is not None and not df.empty and "number" in df.columns and int(df["number"].notna().sum()) >= min_rows


def _empirical_ngram_step(
    numbers: np.ndarray,
    *,
    context_orders: list[int],
    alpha_smoothing: float = 0.5,
    recency_decay: float = 0.5,
) -> dict[str, Any]:
    """Fit multi-order Lidstone-smoothed Markov counts strictly on ``numbers[:t]`` to score ``t``."""
    n = len(numbers)
    decay_val = max(0.0, float(recency_decay))
    weights = np.exp(np.linspace(-decay_val, 0.0, n)) if decay_val > 0 else np.ones(n)
    marginal_counts = np.zeros(10, dtype=float)
    for num, w in zip(numbers, weights):
        marginal_counts[int(num)] += w
    marginal_probs = (marginal_counts + alpha_smoothing) / (np.sum(marginal_counts) + 10.0 * alpha_smoothing)

    ngram_probs = np.zeros(10, dtype=float)
    order_weights = {1: 0.20, 2: 0.35, 3: 0.45, 4: 0.50}
    active_w = 0.0
    for k in context_orders:
        if n <= k:
            continue
        history_key = tuple(int(x) for x in numbers[-k:])
        cands: Counter[int] = Counter()
        for i in range(k, n):
            if tuple(int(x) for x in numbers[i - k : i]) == history_key:
                cands[int(numbers[i])] += 1
        matches = sum(cands.values())
        if matches > 0:
            k_probs = np.array(
                [(cands.get(d, 0) + alpha_smoothing) / (matches + 10.0 * alpha_smoothing) for d in range(10)],
                dtype=float,
            )
            w_k = order_weights.get(k, 0.25)
            ngram_probs += w_k * k_probs
            active_w += w_k

    if active_w > 0:
        combined = 0.65 * (ngram_probs / active_w) + 0.35 * marginal_probs
    else:
        combined = marginal_probs
    combined /= np.sum(combined)

    p_big = float(np.sum(combined[5:]))
    top_digit = int(np.argmax(combined))
    col_scores = {
        "red": float(sum(combined[d] for d in range(10) if "red" in COLOURS_BY_NUMBER.get(d, []))),
        "green": float(sum(combined[d] for d in range(10) if "green" in COLOURS_BY_NUMBER.get(d, []))),
        "violet": float(sum(combined[d] for d in range(10) if "violet" in COLOURS_BY_NUMBER.get(d, []))),
    }
    return {
        "scored_digit": top_digit,
        "scored_bs": "Big" if p_big >= 0.5 else "Small",
        "p_big": p_big,
        "scored_color": max(col_scores, key=lambda c: col_scores[c]),
        "max_prob": float(np.max(combined)),
    }


def walk_forward_backtest(
    df: pd.DataFrame,
    test_rounds: int = 100,
    min_train_rounds: int = 40,
    context_orders: Optional[list[int]] = None,
    alpha_smoothing: float = 0.5,
    recency_decay: float = 0.5,
) -> dict[str, Any] | None:
    """Chronological walk-forward retrospective backtest against Random Walk null baselines."""
    from core.temporal import order_records_chronologically

    if not _validate_df(df, min_rows=min_train_rounds + 10):
        return None

    ordered, _, _ = order_records_chronologically(df)
    ordered = ordered.loc[ordered["number"].notna()].reset_index(drop=True)
    numbers = pd.to_numeric(ordered["number"], errors="coerce").dropna().astype(int).to_numpy().clip(0, 9)
    n_total = len(numbers)
    actual_test = min(int(test_rounds), n_total - int(min_train_rounds))
    if actual_test < 10:
        return None

    orders = list(context_orders or [1, 2, 3])
    start_idx = n_total - actual_test
    digit_correct = 0
    bs_correct = 0
    color_correct = 0
    eval_log: list[dict[str, Any]] = []

    for t in range(start_idx, n_total):
        step = _empirical_ngram_step(
            numbers[:t],
            context_orders=orders,
            alpha_smoothing=alpha_smoothing,
            recency_decay=recency_decay,
        )
        actual_num = int(numbers[t])
        actual_bs = "Big" if actual_num >= 5 else "Small"
        actual_cols = COLOURS_BY_NUMBER.get(actual_num, ["red"])
        d_hit = step["scored_digit"] == actual_num
        b_hit = step["scored_bs"] == actual_bs
        c_hit = step["scored_color"] in actual_cols
        digit_correct += int(d_hit)
        bs_correct += int(b_hit)
        color_correct += int(c_hit)
        period_id = str(ordered["period"].iloc[t]) if "period" in ordered.columns else str(t)
        eval_log.append(
            {
                "period": period_id,
                "actual_number": actual_num,
                "digit_hit": d_hit,
                "actual_bs": actual_bs,
                "bs_hit": b_hit,
                "color_hit": c_hit,
                "p_big": round(step["p_big"], 4),
            }
        )

    m_eval = len(eval_log)
    digit_acc = digit_correct / m_eval
    bs_acc = bs_correct / m_eval
    color_acc = color_correct / m_eval
    binom_digit = stats.binomtest(digit_correct, m_eval, p=0.10, alternative="greater")
    binom_bs = stats.binomtest(bs_correct, m_eval, p=0.50, alternative="greater")

    verdict = (
        f"Out-of-sample retrospective walk-forward ({m_eval} rounds): "
        f"Big/Small Acc={bs_acc:.1%} (p={binom_bs.pvalue:.4f}), "
        f"Digit Acc={digit_acc:.1%} (p={binom_digit.pvalue:.4f})."
    )
    return {
        "mode": "retrospective_walk_forward",
        "test_rounds": m_eval,
        "min_train_rounds": int(min_train_rounds),
        "digit_accuracy": round(digit_acc, 5),
        "bs_accuracy": round(bs_acc, 5),
        "color_accuracy": round(color_acc, 5),
        "binom_digit_p": round(float(binom_digit.pvalue), 6),
        "binom_bs_p": round(float(binom_bs.pvalue), 6),
        "verdict": verdict,
        "eval_log": eval_log,
    }
