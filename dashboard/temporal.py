"""Temporal stability & stationarity tab delegating cleanly to analytics.temporal & evaluation."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analytics.temporal import (
    change_point_detection,
    cusum_analysis,
    rolling_entropy,
    segment_distribution,
)
from evaluation.holdout import compare_digit_distributions


def render_temporal(df: pd.DataFrame, analysis: dict[str, Any]) -> None:
    """Render rolling entropy, CUSUM, segment homogeneity, and multiplicity-calibrated changepoints."""
    if df is None or len(df) < 20:
        st.info("At least 20 usable records are required for temporal stationarity diagnostics.")
        return

    st.markdown("### 1. Chronological Rolling Entropy & Mean-Deviation CUSUM")
    half_len = max(5, len(df) // 2)
    min_win = min(25, half_len)
    max_win = min(300, max(min_win + 1, half_len))
    default_win = max(min_win, min(50, max_win))
    win = int(st.slider("Rolling Entropy Window", min_value=min_win, max_value=max_win, value=default_win))

    c_left, c_right = st.columns(2)
    with c_left:
        ent_df = rolling_entropy(df, window=win)
        if not ent_df.empty:
            fig_e = go.Figure()
            fig_e.add_trace(go.Scatter(
                x=ent_df["start_index"],
                y=ent_df["entropy"],
                mode="lines",
                name="Rolling Entropy (bits)",
                line=dict(color="#0071E3"),
            ))
            fig_e.add_hline(y=3.3219, line_dash="dash", line_color="#64748B", annotation_text="Max Entropy log2(10)=3.322")
            fig_e.update_layout(height=300, margin=dict(l=15, r=15, t=20, b=20), xaxis_title="Window Start", yaxis_title="Bits", template="plotly_white")
            st.plotly_chart(fig_e, width="stretch")

    with c_right:
        cusum_df = cusum_analysis(df)
        if not cusum_df.empty:
            fig_c = go.Figure()
            for digit_val, sub in cusum_df.groupby("digit"):
                fig_c.add_trace(go.Scatter(
                    x=sub["position"],
                    y=sub["cusum"],
                    mode="lines",
                    name=f"Digit {int(digit_val)}",
                ))
            fig_c.add_hline(y=0.0, line_dash="dash", line_color="#64748B")
            fig_c.update_layout(height=300, margin=dict(l=15, r=15, t=20, b=20), xaxis_title="Draw Index", yaxis_title="Digit CUSUM (vs. 0.1)", template="plotly_white")
            st.plotly_chart(fig_c, width="stretch")

    st.divider()
    st.markdown("### 2. Discrete Segment Homogeneity & Multiplicity-Calibrated Shift Scan")
    c_s1, c_s2 = st.columns(2)
    with c_s1:
        mid = len(df) // 2
        half_cmp = compare_digit_distributions(df.iloc[:mid], df.iloc[mid:])
        st.markdown("**First-Half vs. Second-Half Discrete Homogeneity (chi-square)**")
        if half_cmp.get("statistic") is not None:
            st.write(
                f"Train/Early n={half_cmp['train_n']:,} vs. Late n={half_cmp['holdout_n']:,} — "
                f"chi2(df={half_cmp['df']}) = {half_cmp['statistic']:.3f}, "
                f"p = {half_cmp['p_value']:.5f} (Cochran adequate: {half_cmp.get('cochran_adequate', False)})"
            )
        seg_df = segment_distribution(df, chunks=4)
        if not seg_df.empty:
            st.dataframe(seg_df, width="stretch", hide_index=True)

    with c_s2:
        st.markdown("**Permutation-Calibrated Max-|t| Changepoint Scan (FWER <= 0.05)**")
        cps = change_point_detection(df, min_segment=max(20, min(40, len(df) // 4)))
        if cps:
            st.warning(f"Detected {len(cps)} calibrated structural mean shift(s):")
            st.dataframe(pd.DataFrame(cps), width="stretch", hide_index=True)
        else:
            st.success("No globally significant mean shift detected across candidate split indices (FWER-controlled permutation p >= 0.05).")
