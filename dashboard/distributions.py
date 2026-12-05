"""Distributions tab: digits 0-9, Big/Small split, and multilabel colour hypothesis tests."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def _format_p(p: Any) -> str:
    if p is None or (isinstance(p, float) and pd.isna(p)):
        return "—"
    return f"{float(p):.5f}"


def render_distributions(df: pd.DataFrame, analysis: dict[str, Any]) -> None:
    """Render marginal digit, binary Big/Small, and multilabel colour distributions."""
    if df is None or df.empty:
        st.info("No records available in the active dataset.")
        return

    st.markdown("### 1. Marginal Digit Distribution (0–9)")
    num_table = analysis.get("number_table")
    num_test = analysis.get("number_test") or {}
    if isinstance(num_table, pd.DataFrame) and not num_table.empty:
        col_chart, col_tbl = st.columns([1.2, 1.0])
        with col_chart:
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=num_table["number"].astype(str),
                y=num_table["count"],
                name="Observed Count",
                marker_color="#0071E3",
            ))
            fig.add_trace(go.Scatter(
                x=num_table["number"].astype(str),
                y=num_table["expected_count_if_uniform"],
                mode="lines+markers",
                name="Expected Uniform (N/10)",
                line=dict(color="#64748B", dash="dash"),
            ))
            fig.update_layout(height=320, margin=dict(l=15, r=15, t=20, b=20), template="plotly_white")
            st.plotly_chart(fig, width="stretch")
        with col_tbl:
            st.dataframe(num_table, width="stretch", hide_index=True)

        st.caption(
            f"Chi-square(df=9) = {num_test.get('statistic'):.3f} | "
            f"p = {_format_p(num_test.get('p_value'))} | "
            f"Cohen's w = {num_test.get('cohens_w'):.4f} | "
            f"Cochran E >= 5 adequate: {num_test.get('cochran_adequate')}"
            if num_test.get("statistic") is not None
            else (num_test.get("note") or "Insufficient sample.")
        )

    st.divider()
    st.markdown("### 2. Big / Small & Multilabel Colour Partition")
    c_left, c_right = st.columns(2)

    with c_left:
        st.markdown("#### Big (5–9) vs. Small (0–4)")
        bs_table = analysis.get("big_small_table")
        bs_test = analysis.get("big_small_test") or {}
        if isinstance(bs_table, pd.DataFrame) and not bs_table.empty:
            st.dataframe(bs_table, width="stretch", hide_index=True)
        if bs_test.get("big_share") is not None:
            st.caption(
                f"Big Share = {bs_test['big_share']:.4f} "
                f"(95% Wilson CI: [{bs_test['ci95_low']:.4f}, {bs_test['ci95_high']:.4f}]), "
                f"Binomial p = {_format_p(bs_test.get('p_value'))}"
            )

    with c_right:
        st.markdown("#### Multilabel Colour Prevalence & Joint Partition Test")
        col_table = analysis.get("colour_table")
        col_test = analysis.get("colour_test") or {}
        if isinstance(col_table, pd.DataFrame) and not col_table.empty:
            st.dataframe(col_table, width="stretch", hide_index=True)
        if col_test.get("statistic") is not None:
            st.caption(
                f"4-State Partition chi2(df=3) = {col_test['statistic']:.3f}, "
                f"p = {_format_p(col_test.get('p_value'))}, "
                f"Cohen's w = {col_test.get('cohens_w'):.4f} "
                "(Note: Violet overlaps Red on 0 and Green on 5)."
            )
