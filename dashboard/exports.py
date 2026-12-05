"""Reproducible research exports tab delegating cleanly to exports/."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from database.repository import compute_dataframe_sha256
from evaluation.holdout import run_holdout_evaluation
from evaluation.stability import overall_stability_score, sliding_chi_square
from exports.csv_export import export_frequency_table_csv, export_normalized_csv
from exports.json_export import export_diagnostics_json
from exports.latex_report import generate_academic_latex
from exports.narrative_report import generate_academic_html, generate_academic_markdown
from exports.report_export import generate_research_report


@st.cache_data(show_spinner=False, max_entries=4)
def _compile_export_bundle(
    _df: pd.DataFrame,
    dataset_sha256: str,
    source_label: str,
    _quality: dict[str, Any],
    _analysis: dict[str, Any],
    _advanced: dict[str, Any] | None,
    has_advanced: bool,
) -> dict[str, Any]:
    """Compile reproducible export payloads once per dataset snapshot hash."""
    df = _df
    quality = _quality
    analysis = _analysis
    advanced = _advanced if has_advanced else None

    ho = run_holdout_evaluation(df) if len(df) >= 20 else None
    chi_win = sliding_chi_square(df, window=100, step=25) if len(df) >= 100 else pd.DataFrame()
    stab = overall_stability_score(chi_win) if not chi_win.empty else None

    meta: dict[str, Any] = {"dataset_sha256": dataset_sha256}
    if advanced:
        meta["advanced_summary"] = advanced

    full_json = generate_research_report(
        source_label=source_label,
        quality=quality,
        analysis=analysis,
        holdout_results=ho,
        stability_results=stab,
        metadata=meta,
    )
    diag_json = export_diagnostics_json(source_label, quality, analysis)
    norm_csv = export_normalized_csv(df)
    freq_csv = (
        export_frequency_table_csv(analysis["number_table"])
        if isinstance(analysis.get("number_table"), pd.DataFrame)
        else b""
    )
    md_report = generate_academic_markdown(source_label, quality, analysis)
    html_report = generate_academic_html(source_label, quality, analysis)
    latex_report = generate_academic_latex(source_label, quality, analysis, advanced=advanced)

    return {
        "full_json": full_json,
        "diag_json": diag_json,
        "norm_csv": norm_csv,
        "freq_csv": freq_csv,
        "md_report": md_report,
        "html_report": html_report,
        "latex_report": latex_report,
    }


def render_exports(
    df: pd.DataFrame,
    analysis: dict[str, Any],
    quality: dict[str, Any],
    source_label: str = "active_dataset",
    advanced: dict[str, Any] | None = None,
) -> None:
    """Render reproducible report downloads (CSV, RFC-8259 JSON, Markdown, HTML, LaTeX)."""
    if df is None or df.empty:
        st.info("Load or select a validated dataset before generating reports.")
        return

    st.markdown("### Reproducible Research Reports & Provenance Exports")
    dataset_sha256 = compute_dataframe_sha256(df)
    st.code(f"Dataset Content SHA-256: {dataset_sha256}", language=None)

    resolved_advanced = advanced
    if resolved_advanced is None:
        resolved_advanced = st.session_state.get(f"advanced_metrics_{dataset_sha256}")

    bundle = _compile_export_bundle(
        _df=df,
        dataset_sha256=dataset_sha256,
        source_label=source_label,
        _quality=quality,
        _analysis=analysis,
        _advanced=resolved_advanced,
        has_advanced=bool(resolved_advanced),
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.download_button(
            "Download Complete Research JSON",
            data=bundle["full_json"],
            file_name="wingo_research_report.json",
            mime="application/json",
            width="stretch",
        )
        st.download_button(
            "Download Diagnostics JSON",
            data=bundle["diag_json"],
            file_name="wingo_diagnostics.json",
            mime="application/json",
            width="stretch",
        )
    with c2:
        st.download_button(
            "Download Academic Markdown (.md)",
            data=bundle["md_report"].encode("utf-8"),
            file_name="wingo_report.md",
            mime="text/markdown",
            width="stretch",
        )
        st.download_button(
            "Download Academic HTML (.html)",
            data=bundle["html_report"].encode("utf-8"),
            file_name="wingo_report.html",
            mime="text/html",
            width="stretch",
        )
    with c3:
        st.download_button(
            "Download LaTeX Manuscript (.tex)",
            data=bundle["latex_report"].encode("utf-8"),
            file_name="wingo_report.tex",
            mime="application/x-tex",
            width="stretch",
        )
        st.download_button(
            "Download Normalized Records CSV",
            data=bundle["norm_csv"],
            file_name="wingo_normalized_records.csv",
            mime="text/csv",
            width="stretch",
        )
        if bundle["freq_csv"]:
            st.download_button(
                "Download Digit Frequency CSV",
                data=bundle["freq_csv"],
                file_name="wingo_digit_frequencies.csv",
                mime="text/csv",
                width="stretch",
            )

    with st.expander("Preview Markdown Report", expanded=False):
        st.markdown(bundle["md_report"])
