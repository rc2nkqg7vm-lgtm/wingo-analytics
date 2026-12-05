"""Markov chain order selection and conditional independence testing.

Strictly contiguity-aware (respects outage and channel boundaries via
``split_contiguous_blocks``) and guards against degenerate sparse-cell
over-parameterization via Cochran / cell-density adequacy thresholds.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from core.temporal import split_contiguous_blocks


def _encode_series(df: pd.DataFrame, metric: str) -> tuple[list[int], int] | None:
    """Encode a contiguous segment DataFrame into discrete integer states and alphabet size."""
    m = (metric or "big_small").strip().lower()
    if m == "big_small" and "big_small" in df.columns:
        s = df["big_small"].dropna().astype(str).str.strip().str.lower()
        vals = [1 if v == "big" else 0 for v in s if v in {"big", "small"}]
        return vals, 2
    if m == "parity" and "number" in df.columns:
        vals = [int(v) % 2 for v in df["number"].dropna().astype(int).tolist()]
        return vals, 2
    if "number" in df.columns:
        vals = [int(v) for v in df["number"].dropna().astype(int).tolist() if 0 <= int(v) <= 9]
        return vals, 10
    return None


def markov_order_selection(
    df: pd.DataFrame,
    max_order: int = 3,
    metric: str = "big_small",
) -> dict[str, Any] | None:
    """Evaluate Markov orders 0..K using AIC, BIC, and nested G^2 LRTs with sparse-cell guards."""
    if df is None or df.empty or len(df) < 20:
        return None

    blocks = split_contiguous_blocks(df, min_len=2)
    encoded_segments: list[list[int]] = []
    alphabet_size = 2
    for seg in blocks:
        enc = _encode_series(seg, metric)
        if enc and len(enc[0]) >= 2:
            encoded_segments.append(enc[0])
            alphabet_size = enc[1]

    if not encoded_segments:
        return None

    total_obs = sum(len(s) for s in encoded_segments)
    if total_obs < 20:
        return None

    # Cap candidate order so total transition cells <= total_obs / 5 (or order <= 1 fallback)
    feasible_orders: list[int] = [0]
    for k in range(1, max(0, int(max_order)) + 1):
        required_cells = alphabet_size ** (k + 1)
        if (total_obs - k * len(encoded_segments)) >= max(20, 5 * required_cells):
            feasible_orders.append(k)
    capped_max = max(feasible_orders)

    # Evaluate common transition tail targets (observations aligned cleanly across orders up to capped_max)
    ll_by_order: dict[int, float] = {}
    df_params_by_order: dict[int, int] = {}
    n_effective = sum(max(0, len(s) - capped_max) for s in encoded_segments)
    if n_effective < 10:
        capped_max = 0
        n_effective = total_obs

    models: list[dict[str, Any]] = []
    for k in range(0, capped_max + 1):
        if k == 0:
            counts_0: Counter[int] = Counter()
            for s in encoded_segments:
                counts_0.update(s[capped_max:])
            n_k = sum(counts_0.values())
            ll = 0.0
            for c in counts_0.values():
                if c > 0:
                    ll += c * math.log(c / n_k)
            visited_contexts = 1
            theoretical_params = alphabet_size - 1
            free_params = alphabet_size - 1
        else:
            trans_counts: dict[tuple[int, ...], Counter[int]] = defaultdict(Counter)
            for s in encoded_segments:
                if len(s) <= capped_max:
                    continue
                for idx in range(capped_max, len(s)):
                    hist = tuple(s[idx - k:idx])
                    trans_counts[hist][s[idx]] += 1
            ll = 0.0
            for counter in trans_counts.values():
                row_tot = sum(counter.values())
                for c in counter.values():
                    if c > 0:
                        ll += c * math.log(c / row_tot)
            visited_contexts = max(1, len(trans_counts))
            theoretical_params = (alphabet_size ** k) * (alphabet_size - 1)
            # Bill parameters strictly for visited conditioning contexts (not unvisited zero rows)
            free_params = visited_contexts * (alphabet_size - 1)

        aic = 2.0 * free_params - 2.0 * ll
        bic = free_params * math.log(max(2, n_effective)) - 2.0 * ll
        ll_by_order[k] = ll
        df_params_by_order[k] = free_params
        models.append({
            "order": k,
            "free_parameters": int(free_params),
            "theoretical_parameters": int(theoretical_params),
            "visited_contexts": int(visited_contexts),
            "log_likelihood": round(ll, 4),
            "aic": round(aic, 4),
            "bic": round(bic, 4),
            "cochran_feasible": (n_effective / max(1, alphabet_size ** (k + 1))) >= 5.0,
        })

    lrts: list[dict[str, Any]] = []
    for k in range(1, capped_max + 1):
        g2 = max(0.0, 2.0 * (ll_by_order[k] - ll_by_order[k - 1]))
        df_diff = max(1, df_params_by_order[k] - df_params_by_order[k - 1])
        p_val = float(stats.chi2.sf(g2, df=df_diff))
        lrts.append({
            "comparison": f"Order {k - 1} vs Order {k}",
            "g2_statistic": round(g2, 4),
            "df": int(df_diff),
            "p_value": round(p_val, 6),
            "significant_evidence_for_higher_order": bool(p_val < 0.05),
        })

    best_bic = min(models, key=lambda m: m["bic"])["order"]
    best_aic = min(models, key=lambda m: m["aic"])["order"]

    conclusion = (
        f"Evaluated orders 0..{capped_max} on {alphabet_size}-state '{metric}' across {n_effective} contiguous steps "
        f"({len(encoded_segments)} segment(s)). "
    )
    if capped_max < max_order:
        conclusion += f"Higher orders >{capped_max} omitted to avoid sparse-cell overfitting (N/(A^(k+1)) < 5). "
    if best_bic == 0:
        conclusion += "BIC favors Order 0 (memoryless i.i.d. baseline)."
    else:
        conclusion += f"BIC favors Order {best_bic}; inspect LRT p-values and out-of-sample holdout before concluding dependence."

    return {
        "n_effective": int(n_effective),
        "max_order_requested": int(max_order),
        "max_order_evaluated": int(capped_max),
        "metric": metric,
        "alphabet_size": int(alphabet_size),
        "contiguous_segments": len(encoded_segments),
        "models": models,
        "likelihood_ratio_tests": lrts,
        "best_bic_order": int(best_bic),
        "best_aic_order": int(best_aic),
        "conclusion": conclusion,
    }


def second_order_contingency_test(
    df: pd.DataFrame,
    metric: str = "big_small",
) -> dict[str, Any] | None:
    """Contiguity-aware stratified test of X_t vs X_{t-2} conditioned on X_{t-1}."""
    if df is None or df.empty or len(df) < 20:
        return None

    blocks = split_contiguous_blocks(df, min_len=3)
    encoded_segments: list[list[int]] = []
    for seg in blocks:
        enc = _encode_series(seg, metric)
        if enc and len(enc[0]) >= 3:
            encoded_segments.append(enc[0])

    if not encoded_segments:
        return None

    # Build triples strictly within contiguous blocks: (x_{t-1}, x_{t-2}, x_t)
    triples: list[tuple[int, int, int]] = []
    for s in encoded_segments:
        for t in range(2, len(s)):
            triples.append((s[t - 1], s[t - 2], s[t]))

    n_triples = len(triples)
    if n_triples < 15:
        return None

    # Group by conditioning state x_{t-1}
    cond_states = sorted({tr[0] for tr in triples})
    strata: list[dict[str, Any]] = []
    total_chi2 = 0.0
    total_df = 0
    all_adequate = True

    for state in cond_states:
        sub = [(tr[1], tr[2]) for tr in triples if tr[0] == state]
        if len(sub) < 5:
            continue
        ctab = pd.crosstab(pd.Series([a for a, _ in sub]), pd.Series([b for _, b in sub]))
        if ctab.shape[0] < 2 or ctab.shape[1] < 2:
            strata.append({
                "conditioning_state": f"X_(t-1) = {state}",
                "n_samples": len(sub),
                "chi2": 0.0,
                "p_value": 1.0,
                "cochran_adequate": False,
            })
            all_adequate = False
            continue
        chi_res = stats.chi2_contingency(ctab.to_numpy(), correction=False)
        exp = chi_res.expected_freq
        adequate = bool(np.min(exp) >= 1.0 and np.mean(exp >= 5.0) >= 0.80)
        if not adequate:
            all_adequate = False
        total_chi2 += float(chi_res.statistic)
        total_df += int(chi_res.dof)
        strata.append({
            "conditioning_state": f"X_(t-1) = {state}",
            "n_samples": len(sub),
            "chi2": round(float(chi_res.statistic), 4),
            "p_value": round(float(chi_res.pvalue), 6),
            "cochran_adequate": adequate,
        })

    if total_df <= 0:
        return None

    p_cond = float(stats.chi2.sf(total_chi2, df=total_df))
    conclusion = (
        f"Stratified 2nd-order test across {n_triples} contiguous triples: "
        f"chi2_cond = {total_chi2:.4f} (df={total_df}, p={p_cond:.6f}). "
        + (
            "Consistent with conditional independence X_t _|_ X_(t-2) | X_(t-1)."
            if p_cond >= 0.05
            else "Statistically significant 2-step lag dependence detected (exploratory)."
        )
    )
    return {
        "n": int(n_triples),
        "metric": metric,
        "chi2_conditional": round(total_chi2, 4),
        "df": int(total_df),
        "p_value": round(p_cond, 6),
        "cochran_adequate": all_adequate,
        "contiguous_segments": len(encoded_segments),
        "strata": strata,
        "conclusion": conclusion,
    }
