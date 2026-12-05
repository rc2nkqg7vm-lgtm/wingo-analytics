"""Sequences tab: strictly delegates to contiguity-aware analytics.sequences."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analytics.sequences import (
    autocorrelation,
    bitwise_and_xor_diagnostics,
    contiguity_transition_analysis,
    longest_streaks,
    runs_test,
    runs_test_numbers,
)


def render_sequences(df: pd.DataFrame, analysis: dict[str, Any]) -> None:
    """Render contiguity-aware serial dependence, streaks, transitions, ACF, and bitwise checks."""
    if df is None or df.empty:
        st.info("No usable records available.")
        return

    st.markdown("### 1. Contiguity-Aware Serial Independence Tests")
    runs_bs = runs_test(df)
    runs_num = runs_test_numbers(df)
    contig_tr = contiguity_transition_analysis(df)
    streaks = longest_streaks(df)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Contiguous Transition Pairs",
        f"{contig_tr.get('contiguous_pairs', 0):,}",
        delta=f"{contig_tr.get('gap_breaks', 0)} outage break(s)",
    )
    c2.metric(
        "Big/Small Runs Z",
        f"{runs_bs['z_score']:.3f}" if runs_bs.get("z_score") is not None else "—",
        delta=f"p = {runs_bs['p_value']:.4f}" if runs_bs.get("p_value") is not None else "N/A",
    )
    c3.metric(
        "Digit Median Runs Z",
        f"{runs_num['z_score']:.3f}" if runs_num.get("z_score") is not None else "—",
        delta=f"p = {runs_num['p_value']:.4f}" if runs_num.get("p_value") is not None else "N/A",
    )
    c4.metric(
        "Longest Within-Segment Streaks",
        f"{streaks['big_small']['length']} ({streaks['big_small']['value'] or '—'})",
        delta=f"Digit: {streaks['number']['length']} • Colour: {streaks['colour']['length']}",
    )

    st.divider()
    col_acf, col_mat = st.columns(2)
    with col_acf:
        st.markdown("#### Contiguity-Aware Autocorrelation Function (ACF)")
        acf_df = autocorrelation(df, max_lag=20)
        if not acf_df.empty:
            fig_acf = go.Figure()
            fig_acf.add_trace(go.Bar(
                x=acf_df["lag"],
                y=acf_df["autocorrelation"],
                name="Lag Correlation",
                marker_color="#0071E3",
            ))
            fig_acf.add_trace(go.Scatter(
                x=acf_df["lag"],
                y=acf_df["ci_upper"],
                mode="lines",
                line=dict(color="#EF4444", dash="dash"),
                name="+95% Bartlett Band",
            ))
            fig_acf.add_trace(go.Scatter(
                x=acf_df["lag"],
                y=acf_df["ci_lower"],
                mode="lines",
                line=dict(color="#EF4444", dash="dash"),
                name="-95% Bartlett Band",
            ))
            fig_acf.update_layout(
                height=330,
                margin=dict(l=15, r=15, t=20, b=20),
                xaxis_title="Lag (Contiguous Rounds)",
                yaxis_title="Pearson r",
                template="plotly_white",
            )
            st.plotly_chart(fig_acf, width="stretch")
        else:
            st.info("Insufficient contiguous pairs for ACF.")

    with col_mat:
        st.markdown("#### 10×10 Contiguous Digit Transition Matrix")
        mat_df = analysis.get("transition_matrix")
        tr_meta = analysis.get("transition_test") or {}
        if isinstance(mat_df, pd.DataFrame) and not mat_df.empty:
            fig_hm = go.Figure(data=go.Heatmap(
                z=mat_df.to_numpy(),
                x=[str(i) for i in mat_df.columns],
                y=[str(i) for i in mat_df.index],
                colorscale="Blues",
                text=mat_df.to_numpy(),
                texttemplate="%{text}",
            ))
            fig_hm.update_layout(
                height=330,
                margin=dict(l=15, r=15, t=20, b=20),
                xaxis_title="Next Digit X_{t+1}",
                yaxis_title="Current Digit X_t",
            )
            st.plotly_chart(fig_hm, width="stretch")
            if tr_meta.get("note"):
                st.caption(tr_meta["note"])

    st.divider()
    st.markdown("### 2. 4-Bit & Contiguous XOR Hamming Diagnostics")
    xor_info = bitwise_and_xor_diagnostics(df)
    if xor_info.get("bit_stats"):
        st.dataframe(pd.DataFrame(xor_info["bit_stats"]), width="stretch", hide_index=True)
        st.caption(
            f"Contiguous XOR transitions = {xor_info['contiguous_xor_pairs']:,} | "
            f"Mean Hamming weight = {xor_info['mean_xor_hamming']} (expected {xor_info['expected_xor_hamming']}), "
            f"Z = {xor_info['xor_z_score']}, p = {xor_info['xor_p_value']}"
        )
