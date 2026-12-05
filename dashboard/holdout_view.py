"""Holdout, sliding-window stability & sample-size sensitivity evaluation tab."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.analysis import number_distribution
from evaluation.diagnostics import sensitivity_summary
from evaluation.holdout import run_holdout_evaluation
from evaluation.stability import (
    overall_stability_score,
    sliding_big_small_balance,
    sliding_chi_square,
)


def render_holdout_and_stability(df: pd.DataFrame) -> None:
    """Render chronological holdout homogeneity, sliding stability, and sensitivity checks."""
    if df is None or len(df) < 60:
        st.info("At least 60 usable records are required for holdout and sliding-window stability evaluation.")
        return

    st.markdown("### 1. Chronological Split Two-Sample Homogeneity Check")
    train_frac = float(st.slider("Earlier Training Epoch Fraction", min_value=0.50, max_value=0.85, value=0.70, step=0.05, key="ho_frac"))
    ho = run_holdout_evaluation(df, train_fraction=train_frac)
    if "error" in ho:
        st.warning(ho["error"])
    else:
        dig = ho["digit_comparison"]
        bs = ho["big_small_comparison"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Early / Late Split", f"{ho['train_size']:,} / {ho['holdout_size']:,}")
        c2.metric(
            "Digit 2-Sample Chi-Square",
            f"{dig['statistic']:.3f}" if dig.get("statistic") is not None else "—",
            delta=f"p = {dig['p_value']:.4f}" if dig.get("p_value") is not None else "N/A",
        )
        if bs.get("train_big_rate") is not None and bs.get("holdout_big_rate") is not None:
            c3.metric(
                "Big Share (Early -> Late)",
                f"{bs['train_big_rate']:.3f} -> {bs['holdout_big_rate']:.3f}",
                delta=f"z = {bs['z_score']:.3f} (p={bs['p_value']:.4f})",
            )
        else:
            c3.metric(
                "Big Share (Early -> Late)",
                "Unavailable",
                delta=str(bs.get("note", "Requires valid Big/Small labels")),
            )
        c4.metric("Cochran Cell Adequacy", "Adequate" if dig.get("cochran_adequate") else "Sparse Caution")
        st.caption(ho["disclaimer"])

    st.divider()
    st.markdown("### 2. Sliding-Window Distributional Stability (Cochran Min Window >= 50)")
    max_win = min(400, len(df))
    win = int(st.slider("Window Width", min_value=50, max_value=max(50, max_win), value=min(100, max_win), step=25, key="stab_win"))
    step = int(st.slider("Window Step", min_value=10, max_value=max(10, win), value=min(25, win), step=5, key="stab_step"))

    chi_df = sliding_chi_square(df, window=win, step=step)
    bs_df = sliding_big_small_balance(df, window=win, step=step)
    stab_score = overall_stability_score(chi_df)

    if not chi_df.empty:
        s1, s2, s3 = st.columns(3)
        s1.metric("Windows Evaluated", str(stab_score["windows_evaluated"]))
        s2.metric("Raw Stability Rate (p > 0.05)", f"{stab_score['stability_score']:.1%}")
        s3.metric("BH-FDR Stability Rate", f"{stab_score['stability_score_fdr']:.1%}")

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=chi_df["window_end"], y=chi_df["p_value"], mode="lines+markers", name="Raw Window p-value"))
        if "p_fdr" in chi_df.columns:
            fig.add_trace(go.Scatter(x=chi_df["window_end"], y=chi_df["p_fdr"], mode="lines", name="BH-FDR Adjusted p"))
        fig.add_hline(y=0.05, line_dash="dash", line_color="#EF4444", annotation_text="alpha = 0.05")
        fig.update_layout(height=280, margin=dict(l=15, r=15, t=20, b=20), xaxis_title="Window End Index", yaxis_title="p-value", template="plotly_white")
        st.plotly_chart(fig, width="stretch")

    if not bs_df.empty:
        fig_bs = go.Figure()
        fig_bs.add_trace(go.Scatter(x=bs_df["window_end"], y=bs_df["big_rate"], mode="lines", name="Window Big Share"))
        fig_bs.add_hline(y=0.50, line_dash="dash", line_color="#64748B")
        fig_bs.update_layout(height=240, margin=dict(l=15, r=15, t=20, b=20), xaxis_title="Window End Index", yaxis_title="Big Rate", template="plotly_white")
        st.plotly_chart(fig_bs, width="stretch")

    st.divider()
    st.markdown("### 3. Sample-Size Sensitivity Across Prefix Subsamples")
    sens = sensitivity_summary(df, lambda sub: number_distribution(sub)[1])
    if not sens.empty:
        st.dataframe(sens, width="stretch", hide_index=True)
