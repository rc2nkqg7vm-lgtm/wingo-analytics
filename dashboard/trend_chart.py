"""Omission & NIST randomness diagnostics tab."""

from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analytics.omission import (
    compute_bead_road,
    compute_omission_matrix,
    compute_omission_summary,
)
from analytics.randomness import approximate_entropy_test, gap_test, spectral_dft_test
from .theme import render_html


def _get_marker_color(num: int) -> str:
    if num in (0, 5):
        return "#8B5CF6"
    if num in (2, 4, 6, 8):
        return "#EF4444"
    return "#10B981"


def render_trend_chart_tab(clean_df: pd.DataFrame) -> None:
    """Render contiguity-aware digit omission metrics, bead road, and NIST SP 800-22 checks."""
    if clean_df is None or clean_df.empty:
        st.info("No usable records available for omission and spectral analysis.")
        return

    st.markdown("### 1. Contiguity-Aware Digit Omission Matrix & Discrete Geometric Waiting Tests")
    om_summary = compute_omission_summary(clean_df)
    if not om_summary.empty:
        display_cols = [c for c in [
            "digit", "total_hits", "hit_rate", "current_omission",
            "max_omission", "avg_omission", "expected_avg", "chi2_p_value", "zero_hit_null_prob",
        ] if c in om_summary.columns]
        st.dataframe(om_summary[display_cols], width="stretch", hide_index=True)
        st.caption(
            "Omission waiting gaps are measured strictly within contiguous segments (gaps reset across outages). "
            "`chi2_p_value` uses grouped discrete Geometric(p=0.1) chi-square with Cochran E_k >= 5 bin merging."
        )

    om_matrix = compute_omission_matrix(clean_df)
    if not om_matrix.empty:
        tail_mat = om_matrix.tail(120)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=list(range(len(tail_mat))),
            y=tail_mat["number"],
            mode="lines+markers",
            marker=dict(size=8, color=[_get_marker_color(int(v)) for v in tail_mat["number"]]),
            line=dict(color="#94A3B8", width=1),
            text=tail_mat["period"].astype(str),
            name="Digit",
        ))
        fig.update_layout(
            height=300,
            margin=dict(l=15, r=15, t=20, b=20),
            yaxis=dict(tickvals=list(range(10)), title="Digit (0–9)"),
            xaxis_title="Recent Validated Draw Index",
            template="plotly_white",
        )
        st.plotly_chart(fig, width="stretch")

    st.divider()
    st.markdown("### 2. NIST SP 800-22 & Discrete Gap Verification")
    c1, c2, c3 = st.columns(3)
    with c1:
        metric_sel = st.selectbox("Binary Stream Projection", ["big_small", "parity"], key="nist_metric")
        apen = approximate_entropy_test(clean_df, m=2, metric=metric_sel)
        st.markdown("**Approximate Entropy (ApEn, m=2, df=2^m)**")
        if apen:
            st.write(f"stat chi2 = {apen['statistic']:.4f}, df = {apen['df']}, p = {apen['p_value']:.5f}")
            st.caption(apen["conclusion"])
        else:
            st.info("Requires >= 128 valid observations per NIST SP 800-22 bound.")
    with c2:
        dft = spectral_dft_test(clean_df, metric=metric_sel)
        st.markdown("**Spectral DFT Peak Threshold Test**")
        if dft:
            st.write(
                f"N = {dft['n']}, obs below threshold = {dft['observed_below_threshold']} "
                f"(exp {dft['expected_below_threshold']:.1f}), p = {dft['p_value']:.5f}"
            )
            st.caption("NIST recommends N >= 1,000 for high-power asymptotic DFT interpretation.")
        else:
            st.info("Requires >= 100 valid observations.")
    with c3:
        sel_digit = int(st.selectbox("Track Digit for Gap Chi-Square", list(range(10)), key="gap_digit_sel"))
        g_res = gap_test(clean_df, digit=sel_digit)
        st.markdown(f"**Digit {sel_digit} Grouped Gap Test**")
        if g_res:
            st.write(
                f"n_gaps = {g_res['n_gaps']}, mean gap = {g_res['mean_gap']:.2f} "
                f"(exp {g_res['expected_gap']:.1f}), chi2 = {g_res['chi2_statistic']:.3f}, p = {g_res['p_value']:.5f}"
            )
        else:
            st.info("Requires >= 15 within-segment digit gaps.")

    st.divider()
    st.markdown("### 3. Chronological Bead Road Grid (Latest Draws)")
    grid = compute_bead_road(clean_df)
    if any(cell is not None for row in grid for cell in row):
        html_rows = ['<table style="border-collapse:collapse;">']
        for r in grid:
            html_rows.append("<tr>")
            for cell in r:
                if cell is None:
                    html_rows.append('<td style="width:20px;height:20px;border:1px solid #e2e8f0;"></td>')
                else:
                    bs = str(cell.get("big_small", ""))
                    bg = "#DBEAFE" if bs == "Big" else "#FCE7F3"
                    fg = "#1D4ED8" if bs == "Big" else "#BE185D"
                    lbl = "B" if bs == "Big" else "S"
                    safe_period = html.escape(str(cell.get("period", "")), quote=True)
                    safe_number = html.escape(str(cell.get("number", "")), quote=True)
                    html_rows.append(
                        f'<td style="width:22px;height:22px;border:1px solid #cbd5e1;background:{bg};color:{fg};'
                        f'text-align:center;font-size:11px;font-weight:700;" title="Period {safe_period}: {safe_number}">{lbl}</td>'
                    )
            html_rows.append("</tr>")
        html_rows.append("</table>")
        render_html("".join(html_rows))
