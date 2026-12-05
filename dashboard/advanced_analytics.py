"""Advanced stochastic dynamics, changepoints, complexity & exploratory FDR tab."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from scipy import stats
import streamlit as st

from analytics.advanced_fdr import storey_q_values
from analytics.changepoint import bayesian_online_changepoint_detection, pelt_segmentation
from analytics.complexity import (
    lempel_ziv_complexity,
    multiscale_entropy,
    permutation_entropy_and_complexity,
    sample_entropy,
)
from analytics.markov_order import markov_order_selection, second_order_contingency_test
from analytics.significance import summary_of_tests
from analytics.sprt import wald_sprt_test
from analytics.wavelet import continuous_wavelet_transform
from database.repository import compute_dataframe_sha256


@st.cache_data(show_spinner=False, max_entries=8)
def _compute_advanced_diagnostics(
    _df: pd.DataFrame,
    dataset_sha256: str,
    m_metric: str,
) -> dict[str, Any]:
    """Compute and cache expensive Tab 5 stochastic diagnostics per snapshot hash and metric."""
    df = _df
    mk = markov_order_selection(df, max_order=3, metric=m_metric)
    mk2 = second_order_contingency_test(df, metric=m_metric)
    cwt = continuous_wavelet_transform(df, metric="number")
    lz = lempel_ziv_complexity(df, metric="big_small")
    samp = sample_entropy(df, metric="number")
    pe = permutation_entropy_and_complexity(df, metric="number")
    mse = multiscale_entropy(df, max_scale=8, metric="number")
    pelt = pelt_segmentation(df, penalty_factor=3.0, metric="number")
    bocpd = bayesian_online_changepoint_detection(df, hazard_rate=1.0 / max(50, len(df) // 2))
    sprt = wald_sprt_test(df, p0=0.50, p1=0.55)

    exploratory_tests: list[dict[str, Any]] = []
    if mk and mk.get("likelihood_ratio_tests"):
        for lrt in mk["likelihood_ratio_tests"]:
            exploratory_tests.append(
                {"name": f"Markov LRT ({m_metric}: {lrt['comparison']})", "p_value": lrt["p_value"]}
            )
    if mk2 and mk2.get("p_value") is not None:
        exploratory_tests.append(
            {"name": f"2nd-Order Conditional Independence ({m_metric})", "p_value": mk2["p_value"]}
        )
    if cwt and cwt.get("global_p_value") is not None:
        exploratory_tests.append(
            {"name": "Wavelet Global Spectrum (FWER-calibrated)", "p_value": float(cwt["global_p_value"])}
        )
    if lz and lz.get("p_value") is not None:
        exploratory_tests.append(
            {"name": "Lempel-Ziv Permutation Null", "p_value": float(lz["p_value"])}
        )
    if pelt:
        n_obs = int(pelt.get("n", len(df)))
        if pelt.get("num_segments", 1) > 1 and "number" in df.columns:
            vals = df["number"].dropna().to_numpy(dtype=float)
            bounds = [0] + list(pelt.get("changepoints", [])) + [len(vals)]
            groups = [vals[bounds[i] : bounds[i + 1]] for i in range(len(bounds) - 1) if bounds[i + 1] > bounds[i]]
            if len(groups) >= 2:
                _, raw_f_p = stats.f_oneway(*groups)
                pelt_p = min(1.0, float(raw_f_p) * max(1, n_obs - 9)) if math.isfinite(float(raw_f_p)) else 1.0
            else:
                pelt_p = 1.0
        else:
            pelt_p = 1.0
        exploratory_tests.append({"name": "PELT Mean-Shift Segmentation (Post-Selection)", "p_value": round(pelt_p, 6)})
    if bocpd:
        cands = bocpd.get("detected_changepoints") or []
        n_obs = max(1, int(bocpd.get("n", len(df))))
        z_vals = [float(d.get("z_confirmation", 0.0)) for d in cands if "z_confirmation" in d]
        if z_vals:
            best_z = max(z_vals)
            raw_p = float(2.0 * stats.norm.sf(best_z))
            bocpd_p = min(1.0, raw_p * max(1, n_obs - 40))
        elif cands:
            bocpd_p = min(1.0, max(0.0, 1.0 - max(float(d.get("probability", 0.0)) for d in cands)))
        else:
            bocpd_p = 1.0
        exploratory_tests.append({"name": "BOCPD Online Shift Confirmation", "p_value": round(bocpd_p, 6)})
    if sprt and sprt.get("trajectory"):
        max_abs_llr = max(abs(float(v)) for v in sprt["trajectory"])
        sprt_p = min(1.0, float(math.exp(-max(0.0, max_abs_llr))))
        exploratory_tests.append({"name": "Wald SPRT Anytime-Valid Bound (exp(-|LLR|))", "p_value": round(sprt_p, 6)})

    return {
        "mk": mk,
        "mk2": mk2,
        "cwt": cwt,
        "lz": lz,
        "samp": samp,
        "pe": pe,
        "mse": mse,
        "pelt": pelt,
        "bocpd": bocpd,
        "sprt": sprt,
        "exploratory_tests": exploratory_tests,
    }


def render_advanced_analytics_tab(df: pd.DataFrame) -> None:
    """Render Markov order selection, Wavelet spectral power, complexity, PELT/BOCPD, and FDR."""
    if df is None or len(df) < 30:
        st.info("At least 30 usable records are required for advanced stochastic diagnostics.")
        return

    dataset_sha256 = compute_dataframe_sha256(df)

    st.markdown("### 1. Contiguity-Aware Markov Chain Order Selection (Sparse-Guarded)")
    m_metric = st.selectbox("Markov State Encoding", ["big_small", "parity", "number"], key="adv_mk_metric")

    bundle = _compute_advanced_diagnostics(df, dataset_sha256, m_metric)
    mk = bundle["mk"]
    mk2 = bundle["mk2"]
    cwt = bundle["cwt"]
    lz = bundle["lz"]
    samp = bundle["samp"]
    pe = bundle["pe"]
    mse = bundle["mse"]
    pelt = bundle["pelt"]
    bocpd = bundle["bocpd"]
    sprt = bundle["sprt"]
    exploratory_tests = bundle["exploratory_tests"]

    st.session_state[f"advanced_metrics_{dataset_sha256}"] = {
        "lz": lz,
        "sampen": samp,
        "pe": pe,
        "markov_order": mk,
    }

    c1, c2 = st.columns(2)
    with c1:
        if mk:
            st.dataframe(pd.DataFrame(mk["models"]), width="stretch", hide_index=True)
            st.caption(mk["conclusion"])
        if mk and mk.get("likelihood_ratio_tests"):
            st.dataframe(pd.DataFrame(mk["likelihood_ratio_tests"]), width="stretch", hide_index=True)
    with c2:
        if mk2:
            st.metric("2nd-Order Conditional Test", f"p = {mk2['p_value']:.5f}", delta=f"chi2={mk2['chi2_conditional']}, df={mk2['df']}")
            st.dataframe(pd.DataFrame(mk2["strata"]), width="stretch", hide_index=True)

    st.divider()
    st.markdown("### 2. Continuous Wavelet Spectrum (Calibrated 95% Threshold)")
    if cwt:
        if cwt.get("has_contiguity_breaks"):
            st.warning(f"Sequence contains {cwt['contiguous_segments']} contiguous segment(s); CWT evaluates each block independently.")
        fig_wv = go.Figure()
        fig_wv.add_trace(go.Scatter(
            x=cwt["fourier_periods"],
            y=cwt["global_power"],
            mode="lines+markers",
            name="Global Wavelet Power",
            line=dict(color="#0071E3"),
        ))
        fig_wv.add_trace(go.Scatter(
            x=cwt["fourier_periods"],
            y=cwt["global_signif_95"],
            mode="lines",
            name="95% FWER White-Noise Threshold",
            line=dict(color="#EF4444", dash="dash"),
        ))
        fig_wv.update_layout(
            height=300,
            margin=dict(l=15, r=15, t=20, b=20),
            xaxis_type="log",
            xaxis_title="Fourier Period (Rounds)",
            yaxis_title="Normalized Power",
            template="plotly_white",
        )
        st.plotly_chart(fig_wv, width="stretch")
        st.caption(cwt["interpretation"])

    st.divider()
    st.markdown("### 3. Algorithmic & Contiguity-Aware Nonlinear Complexity")
    k1, k2, k3 = st.columns(3)
    if lz:
        k1.metric("Lempel-Ziv Phrases", str(lz["lz_complexity"]), delta=f"Null {lz['null_mean']} ± {lz['null_std']} (p={lz['p_value']})")
    if samp:
        k2.metric("Sample Entropy (m=2)", f"{samp['sample_entropy']}" if samp["sample_entropy"] is not None else "—", delta=f"{samp['contiguous_segments']} seg(s)")
    if pe:
        k3.metric("Permutation Entropy H_norm", f"{pe['permutation_entropy']:.4f}", delta=f"C_JS = {pe['statistical_complexity']:.4f}")

    if mse and mse.get("scales"):
        fig_mse = go.Figure(go.Scatter(
            x=[s["scale"] for s in mse["scales"]],
            y=[s["sample_entropy"] for s in mse["scales"]],
            mode="lines+markers",
            name="SampEn(scale)",
        ))
        fig_mse.update_layout(height=250, margin=dict(l=15, r=15, t=20, b=20), xaxis_title="Coarse-Graining Scale", yaxis_title="SampEn", template="plotly_white")
        st.plotly_chart(fig_mse, width="stretch")

    st.divider()
    st.markdown("### 4. Structural Changepoints (PELT & BOCPD) & Sequential SPRT")
    c_cp1, c_cp2 = st.columns(2)
    with c_cp1:
        if pelt:
            st.write(f"**PELT Optimal Segmentation:** {pelt['num_segments']} segment(s), changepoint indices = `{pelt['changepoints']}`")
        if bocpd:
            st.write(f"**BOCPD Regime Detection:** {bocpd['num_regimes_detected']} candidate shift(s)")
            st.caption(bocpd["interpretation"])
    with c_cp2:
        if sprt:
            st.write(f"**Wald SPRT (H0: p=0.50):** `{sprt['decision']}`")
            fig_sp = go.Figure()
            fig_sp.add_trace(go.Scatter(y=sprt["trajectory"], mode="lines", name="Cum. LLR"))
            fig_sp.add_hline(y=sprt["upper_boundary"], line_dash="dash", line_color="#EF4444", annotation_text="Reject H0")
            fig_sp.add_hline(y=sprt["lower_boundary"], line_dash="dash", line_color="#10B981", annotation_text="Accept H0")
            fig_sp.update_layout(height=240, margin=dict(l=10, r=10, t=15, b=15), template="plotly_white")
            st.plotly_chart(fig_sp, width="stretch")

    if exploratory_tests:
        st.divider()
        st.markdown("### 5. Exploratory Multiplicity Ledger (BH-FDR & Storey q-values)")
        summary_df = summary_of_tests(exploratory_tests, correction="bh")
        q_info = storey_q_values([t["p_value"] for t in exploratory_tests])
        summary_df["storey_q"] = q_info.get("q_values", summary_df["adjusted_p"])
        st.dataframe(summary_df, width="stretch", hide_index=True)
        pi0_disp = q_info.get("pi0_estimate", q_info.get("pi0", 1.0))
        st.caption(f"Estimated null proportion pi0 = {pi0_disp:.3f}. {q_info.get('interpretation', '')}")
