"""Research Calibration, Independence (N_eff), and Conformal Diagnostics Views."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .theme import metric_card


def render_research_audit_summary(bench: dict[str, Any]) -> None:
    """Render N_eff independence, anomaly/leakage flags, calibration and conformal metrics."""
    if not bench or bench.get("status") != "completed":
        st.info("Run a retrospective model benchmark first to inspect N_eff independence and calibration audits.")
        return

    indep = bench.get("independence") or {}
    anoms_raw = bench.get("anomalies")
    if isinstance(anoms_raw, dict):
        anoms = list(anoms_raw.get("alerts") or [])
    elif isinstance(anoms_raw, list):
        anoms = anoms_raw
    else:
        anoms = []
    models = bench.get("models") or []

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Models Evaluated", str(indep.get("nominal_models", indep.get("n_models", len(models)))))
    with c2:
        n_nom = max(1.0, float(indep.get("nominal_models", len(models)) or 1.0))
        n_eff_val = float(indep.get("n_eff", 1.0))
        red_ratio = float(indep.get("redundancy_ratio", n_eff_val / n_nom))
        metric_card(
            "Effective Independent Count (N_eff)",
            f"{n_eff_val:.2f}",
            delta=f"Redundancy ratio: {red_ratio:.2f}",
        )
    with c3:
        metric_card(
            "Mean Pairwise Corr",
            f"{float(indep.get('mean_pairwise_corr', 0.0)):.3f}",
            delta=f"Max |r|: {float(indep.get('max_abs_corr', indep.get('max_pairwise_corr', 0.0))):.3f}",
        )
    with c4:
        pass_cnt = sum(1 for m in models if m.get("validation_status") == "PASSED")
        metric_card("Validation Gate Passes", f"{pass_cnt} / {len(models)}")

    note_txt = indep.get("interpretation") or indep.get("method")
    if note_txt:
        st.caption(str(note_txt))

    if anoms:
        st.warning("Research Integrity & Confidence Anomalies Flagged:")
        for a in anoms:
            if isinstance(a, dict):
                st.write(f"- **[{str(a.get('severity', 'info')).upper()}]** {a.get('message', '')}")
            else:
                st.write(f"- {a}")
    else:
        st.success("Zero confidence-inflation anomalies (>65%) or suspicious leakage spikes detected on chronological holdout.")

    corr_mat = indep.get("correlation_matrix") or {}
    if corr_mat:
        model_names = indep.get("model_names")
        if isinstance(corr_mat, list) and model_names and len(model_names) == len(corr_mat):
            corr_df = pd.DataFrame(corr_mat, index=model_names, columns=model_names)
        else:
            corr_df = pd.DataFrame(corr_mat)
        fig = go.Figure(
            data=go.Heatmap(
                z=corr_df.values,
                x=list(corr_df.columns),
                y=list(corr_df.index),
                colorscale="RdBu",
                zmid=0.0,
                zmin=-1.0,
                zmax=1.0,
            )
        )
        fig.update_layout(
            title="Pairwise Model Probability Residual Correlation Matrix",
            height=360,
            margin=dict(l=20, r=20, t=40, b=20),
            template="plotly_white",
        )
        st.plotly_chart(fig, width="stretch")

    # Conformal summary table
    conf_rows = []
    for m in models:
        c = m.get("conformal") or {}
        conf_rows.append(
            {
                "Model": m.get("model_name"),
                "Validation": m.get("validation_status"),
                "ECE": m.get("ece"),
                "Brier": m.get("brier"),
                "LogLoss": m.get("log_loss"),
                "Conformal Coverage": c.get("coverage"),
                "Abstention Rate": c.get("abstention_rate"),
            }
        )
    if conf_rows:
        st.dataframe(pd.DataFrame(conf_rows), width="stretch", hide_index=True)
