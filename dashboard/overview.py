"""Overview tab: primary confirmatory hypothesis tests, effect sizes, and multiplicity control."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .theme import ACCENT_GREEN, ERROR_RED, WARN_AMBER, metric_card, render_html


def _p_label(p: Any) -> str:
    if p is None:
        return "N/A"
    p_f = float(p)
    if p_f < 0.01:
        return f"p = {p_f:.4f} (strong dev.)"
    if p_f < 0.05:
        return f"p = {p_f:.4f} (marginal < 0.05)"
    return f"p = {p_f:.4f} (null compatible)"


def _p_colour(p: Any) -> str:
    if p is None:
        return "#64748B"
    p_f = float(p)
    if p_f < 0.01:
        return ERROR_RED
    if p_f < 0.05:
        return WARN_AMBER
    return ACCENT_GREEN


def render_overview(analysis: dict[str, Any], quality: dict[str, Any]) -> None:
    """Render primary confirmatory summary, digit bar chart, and FWER/FDR table."""
    num_test = analysis.get("number_test") or {}
    bs_test = analysis.get("big_small_test") or {}
    col_test = analysis.get("colour_test") or {}
    trans = analysis.get("transition_test") or {}
    mt = analysis.get("multiple_testing") or {}

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        metric_card(
            "Usable Draws (N)",
            f"{quality.get('rows_usable', 0):,}",
            delta=f"{quality.get('contiguous_segments', 1)} contiguous seg(s)",
        )
    with c2:
        p_num = num_test.get("p_value")
        w_eff = num_test.get("cohens_w")
        metric_card(
            "Digit Chi-Square (df=9)",
            f"{num_test['statistic']:.2f}" if num_test.get("statistic") is not None else "—",
            delta=f"{_p_label(p_num)} • w={w_eff:.3f}" if w_eff is not None else _p_label(p_num),
        )
    with c3:
        share = bs_test.get("big_share")
        metric_card(
            "Big Ratio (5–9)",
            f"{share:.2%}" if share is not None else "—",
            delta=_p_label(bs_test.get("p_value")),
        )
    with c4:
        p_col = col_test.get("p_value")
        metric_card(
            "Joint Colour (df=3)",
            f"{col_test['statistic']:.2f}" if col_test.get("statistic") is not None else "—",
            delta=_p_label(p_col),
        )
    with c5:
        p_tr = trans.get("p_value_permutation") if trans.get("p_value_permutation") is not None else trans.get("p_value")
        cv = trans.get("cramers_v")
        metric_card(
            "Transition Indep.",
            f"V={cv:.3f}" if cv is not None else "—",
            delta=_p_label(p_tr),
        )

    st.markdown("#### Observed Digit Distribution vs. Discrete Uniform Expectation (p = 0.10)")
    num_table = analysis.get("number_table")
    if isinstance(num_table, pd.DataFrame) and not num_table.empty:
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=num_table["number"].astype(str),
            y=num_table["observed_share"],
            error_y=dict(
                type="data",
                symmetric=False,
                array=(num_table["ci95_high"] - num_table["observed_share"]).clip(lower=0),
                arrayminus=(num_table["observed_share"] - num_table["ci95_low"]).clip(lower=0),
            ),
            name="Observed Share (95% Wilson CI)",
            marker_color="#0071E3",
        ))
        fig.add_hline(y=0.10, line_dash="dash", line_color="#64748B", annotation_text="Uniform Null (10%)")
        fig.update_layout(
            height=340,
            margin=dict(l=20, r=20, t=20, b=20),
            yaxis_title="Share of Draws",
            xaxis_title="Digit (0–9)",
            yaxis_tickformat=".1%",
            template="plotly_white",
        )
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("No usable digit records to plot.")

    st.markdown("#### Research-Wide Multiple-Testing Control (Confirmatory Family)")
    mt_tests = mt.get("tests") or []
    if mt_tests:
        mt_df = pd.DataFrame(mt_tests)
        st.dataframe(mt_df, width="stretch", hide_index=True)
        any_fdr = mt.get("any_fdr_significant", False)
        verdict_color = ERROR_RED if any_fdr else ACCENT_GREEN
        verdict_text = (
            "At least one confirmatory test rejected the null after BH-FDR (0.05) correction."
            if any_fdr
            else "No confirmatory test survived BH-FDR (0.05) or Holm FWER (0.05) adjustment."
        )
        render_html(
            f'<div style="padding:10px 14px;border-left:4px solid {verdict_color};background:#f8fafc;border-radius:8px;font-size:0.88rem;">'
            f'<strong>Multiplicity Verdict:</strong> {html.escape(verdict_text)} '
            f'<span style="color:#64748B;">({html.escape(str(analysis.get("disclaimer", "")))})</span></div>'
        )
    else:
        st.info("Insufficient data for family-wise multiplicity summary.")
