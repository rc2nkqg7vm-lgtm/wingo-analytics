"""WinGo Live AI, GPU & Statistical Research Command Center — Unified Platform Entrypoint."""

from __future__ import annotations

from datetime import datetime, time as dt_time
import hashlib
import html
import logging
import os
import sys
from typing import Any
import uuid

import pandas as pd
import streamlit as st

from analytics.ml_tiers import ML_SCALE_TIERS, USER_GPU_MODES, normalize_ml_scale_tier
from compute.gpu_manager import probe_gpu_capabilities
from core.analysis import run_full_analysis
from core.ingest import infer_channel_from_filename, normalize_records, read_uploaded_file
from core.validation import validate_records
from dashboard.advanced_analytics import render_advanced_analytics_tab
from dashboard.data_quality import render_data_quality
from dashboard.dataset_management import render_dataset_management
from dashboard.distributions import render_distributions
from dashboard.exports import render_exports
from dashboard.holdout_view import render_holdout_and_stability
from dashboard.live_feed import render_live_feed_panel
from dashboard.live_home import render_live_command_home
from dashboard.model_benchmark_view import render_model_benchmark_and_mlops
from dashboard.operations_view import render_operations_panel
from dashboard.overview import render_overview
from dashboard.parameters_view import render_parameters_panel
from dashboard.sequences_page import render_sequences
from dashboard.temporal import render_temporal
from dashboard.theme import inject_css, render_apple_hero, render_html
from dashboard.trend_chart import render_trend_chart_tab
from database.connection import (
    get_db_path,
    get_db_watermark,
    invalidate_db_watermark,
    scoped_connection,
)
from database.repository import (
    compute_dataframe_sha256,
    export_live_parquet_snapshot,
    list_channels,
    load_records_decoupled,
    save_import_batch,
    save_raw_rows,
    save_records,
)
from database.schema import initialize_schema
from operations.auth import evaluate_studio_request_access
from operations.parameters import ParameterManager
from operations.process_control import register_process, stop_all_processes
from services.fetcher import get_fetcher
from services.live_trainer import filter_live_dataframe, select_live_channel_ids
from time_service.clock import (
    DEFAULT_DISPLAY_TZ,
    IST_DISPLAY_LABEL,
    filter_frame_by_ist_window,
    now_ist,
)

_logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="WinGo Live AI & GPU Command Center",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()

if "pytest" not in sys.modules and "streamlit" in " ".join(sys.argv).lower():
    try:
        register_process("ui", os.getpid(), metadata={"port": 8501})
    except Exception:
        pass


@st.cache_data(show_spinner=False, ttl=120)
def _cached_validation(
    _raw_df: pd.DataFrame,
    cache_key: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    _ = cache_key
    if _raw_df is None or _raw_df.empty:
        return (
            pd.DataFrame(),
            pd.DataFrame(),
            {"rows_usable": 0, "rows_uploaded": 0, "contiguous_segments": 0},
        )
    usable, issues, quality = validate_records(_raw_df)
    return usable, issues, quality


@st.cache_data(show_spinner=False, ttl=120)
def _cached_full_analysis(
    _usable_df: pd.DataFrame,
    cache_key: str,
) -> dict[str, Any]:
    _ = cache_key
    if _usable_df is None or _usable_df.empty:
        return {}
    return run_full_analysis(_usable_df)


@st.cache_data(show_spinner=False, ttl=120)
def _cached_validation_and_analysis(
    _raw_df: pd.DataFrame,
    cache_key: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any]]:
    _ = cache_key
    usable, issues, quality = _cached_validation(_raw_df, cache_key)
    analysis = _cached_full_analysis(usable, f"analysis:{cache_key}")
    return usable, issues, quality, analysis


def _load_db_inventory() -> tuple[list[dict[str, Any]], tuple[int, str, str]]:
    db_path = get_db_path()
    wm = get_db_watermark(db_path)
    if not db_path.exists() or wm[0] == 0:
        return [], wm
    try:
        with scoped_connection(db_path, read_only=True, timeout=3.0) as conn:
            return list_channels(conn), wm
    except Exception as exc:
        _logger.debug("Channel inventory query deferred (%s)", exc)
        return [], wm


def main() -> None:
    if not os.environ.get("PYTEST_CURRENT_TEST"):
        try:
            from services.edge_publisher import load_project_env_file

            load_project_env_file()
        except Exception:
            pass
    try:
        req_headers = dict(getattr(getattr(st, "context", None), "headers", {}) or {})
    except Exception:
        req_headers = {}
    studio_ok, studio_reason = evaluate_studio_request_access(req_headers)
    if not studio_ok:
        st.error(f"🛑 403 Unauthorized: {studio_reason}")
        st.stop()

    db_path = get_db_path()
    pm = ParameterManager(db_path)
    gpu_hw = probe_gpu_capabilities()
    channels_info, watermark = _load_db_inventory()

    if st.session_state.get("platform_killed"):
        st.error(
            "🛑 Kill Switch triggered. All background workers, AI/GPU trainers, API, and UI processes "
            "have been instructed to shut down cleanly. Run `WinGo_Command_Center.bat` or `start_platform.bat` to relaunch."
        )
        return

    with st.sidebar:
        cuda_txt = f"{gpu_hw.device_name} ({gpu_hw.vram_free_mb:.0f} MB Free)" if gpu_hw.cuda_available else "CPU Mode"
        render_html(
            f"""
            <div style="background:linear-gradient(135deg, rgba(0,113,227,0.10) 0%, rgba(88,86,214,0.10) 100%); border:1px solid rgba(0,113,227,0.18); border-radius:18px; padding:14px 16px; margin-bottom:12px;">
                <div style="font-size:0.70rem; font-weight:800; text-transform:uppercase; color:#0071E3; letter-spacing:0.06em;">WinGo Command Center</div>
                <div style="font-size:1.08rem; font-weight:800; color:#0F172A; margin:2px 0;">AI · GPU · YaarWin Live</div>
                <div style="font-size:0.74rem; color:#0F172A; margin-top:4px; font-weight:600;">⚡ {html.escape(cuda_txt, quote=True)}</div>
            </div>
            """
        )

        workspace_options = [
            "🎯 Live AI Command Home",
            "📊 Statistical Research",
            "📡 Live Feed & Sources",
            "🤖 24-Model AI & GPU Lab",
            "⚙️ Parameters & Tuning",
            "🛡️ Operations & Kill Switch",
        ]
        workspace_nav = st.radio(
            "Command Navigation",
            workspace_options,
            index=0,
            key="workspace_nav",
        )

        st.divider()
        st.markdown("#### ⚡ GPU & AI Power Mode")
        saved_gpu_mode = normalize_ml_scale_tier(str(pm.get("mlops", "gpu_mode")))
        mode_idx = list(USER_GPU_MODES).index(saved_gpu_mode) if saved_gpu_mode in USER_GPU_MODES else 0
        selected_gpu_mode = st.selectbox(
            "RTX Compute Mode",
            options=list(USER_GPU_MODES),
            index=mode_idx,
            format_func=lambda k: ML_SCALE_TIERS[k]["label"],
            key="gpu_mode_select",
        )
        if selected_gpu_mode != saved_gpu_mode:
            try:
                pm.set_parameter("mlops", "gpu_mode", selected_gpu_mode, actor="ui_sidebar", reason="sidebar_gpu_mode")
            except Exception:
                pass
        mode_spec = ML_SCALE_TIERS[selected_gpu_mode]
        st.caption(
            f"Width={mode_spec['hidden_dim']} · Depth={mode_spec['depth']} · "
            f"Epochs={mode_spec['seq_epochs']} · Trees={mode_spec['xgb_estimators']}"
        )

        with st.expander("🎛️ Markov Chain Constants", expanded=False):
            mk_order = st.slider("Max Markov Order", 1, 7, int(pm.get("mlops", "markov_max_order")), key="sb_mk_order")
            mk_alpha = st.slider("Dirichlet Prior (α)", 0.10, 12.0, float(pm.get("mlops", "markov_alpha")), step=0.05, key="sb_mk_alpha")
            mk_hl = st.slider("Recency Half-Life (draws)", 50, 5000, int(pm.get("mlops", "markov_decay_halflife")), step=50, key="sb_mk_hl")
            mk_temp = st.slider("Calibration Temp (τ)", 0.30, 3.00, float(pm.get("mlops", "markov_temperature")), step=0.05, key="sb_mk_temp")
            if st.button("Apply Markov Constants", key="sb_apply_mk_btn", width="stretch"):
                pm.set_parameter("mlops", "markov_max_order", mk_order, actor="ui_sidebar", reason="markov_tuning")
                pm.set_parameter("mlops", "markov_alpha", mk_alpha, actor="ui_sidebar", reason="markov_tuning")
                pm.set_parameter("mlops", "markov_decay_halflife", mk_hl, actor="ui_sidebar", reason="markov_tuning")
                pm.set_parameter("mlops", "markov_temperature", mk_temp, actor="ui_sidebar", reason="markov_tuning")
                st.toast("Multi-Parameter Markov constants updated.")

        st.divider()
        st.markdown("#### 📡 Live Dataset Source")
        source_mode = st.radio(
            "Signal Input (Live-Only)",
            ["Live DuckDB + YaarWin Sync", "Upload Historical CSV / Excel / Parquet"],
            index=0,
            key="source_mode_radio",
        )

    raw_df = pd.DataFrame()
    source_label = "live_duckdb"
    channel_label = "wingo_30s"
    import_notes: list[str] = []

    if source_mode == "Live DuckDB + YaarWin Sync":
        live_channels = select_live_channel_ids(
            [str(c["channel_id"]) for c in channels_info if c.get("channel_id")]
        )
        ch_options = ["all"] + live_channels
        selected_ch = st.sidebar.selectbox("Channel Scope", ch_options, index=0, key="db_channel_select")
        if st.sidebar.button("⚡ Sync YaarWin Live Now", key="sb_sync_yw_btn", width="stretch"):
            res = get_fetcher(db_path=db_path).sync_latest_yaarwin(page_size=20, force=True)
            if res.get("success"):
                invalidate_db_watermark()
                st.sidebar.success(f"Synced +{res.get('records_added', 0)} round(s) (latest {res.get('latest_period')}).")
            else:
                st.sidebar.warning(f"Sync notice: {res.get('error', 'No data')}")

        try:
            if selected_ch == "all":
                raw_df = load_records_decoupled("all", db_path=db_path, timeout=5.0)
                source_label = "duckdb_live:all"
                channel_label = "wingo_30s"
            else:
                raw_df = load_records_decoupled(selected_ch, db_path=db_path, channel_id=selected_ch, timeout=5.0)
                source_label = f"duckdb_live:{selected_ch}"
                channel_label = selected_ch
        except Exception as exc:
            _logger.warning("Decoupled records load notice: %s", exc)
            raw_df = pd.DataFrame()

        if not raw_df.empty and "channel_id" in raw_df.columns:
            raw_df = filter_live_dataframe(raw_df)
        if not raw_df.empty and "event_time_utc" in raw_df.columns and "timestamp" not in raw_df.columns:
            raw_df = raw_df.rename(columns={"event_time_utc": "timestamp"})
        if raw_df.empty:
            st.sidebar.info("Live archive empty. Click '⚡ Sync YaarWin Live Now' or upload CSV/Parquet history.")
    else:
        with st.sidebar:
            uploaded = st.file_uploader(
                "Upload Historical Dataset",
                type=["csv", "xlsx", "xls", "parquet"],
                key="upload_widget",
            )
            inferred_ch = infer_channel_from_filename(uploaded.name) if uploaded is not None else "wingo_30s"
            custom_channel = st.text_input("Target Channel ID", value=inferred_ch, key="upload_channel_id").strip() or inferred_ch
            persist_btn = st.button("Save Batch to DuckDB", key="persist_upload_btn", disabled=(uploaded is None))

        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            payload_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            try:
                parsed = read_uploaded_file(uploaded, uploaded.name)
            except Exception as upload_exc:
                st.error(f"Could not parse uploaded file '{uploaded.name}': {upload_exc}")
                return
            norm_df, import_notes = normalize_records(parsed, default_channel_id=custom_channel)
            raw_df = norm_df
            source_label = f"upload:{uploaded.name}"
            channel_label = custom_channel
            with st.sidebar.expander("Show Raw Unfiltered Input & Cleaning Details", expanded=False):
                if import_notes:
                    for note in import_notes:
                        st.caption(f"• {note}")
                st.dataframe(parsed.head(50), width="stretch", hide_index=True)

            if persist_btn:
                usable_up, _, _ = validate_records(norm_df)
                ext = uploaded.name.lower().rsplit(".", 1)[-1] if "." in uploaded.name else "csv"
                src_type = "excel" if ext in {"xlsx", "xls"} else ("parquet" if ext == "parquet" else "csv")
                batch_id = f"{src_type}_{payload_sha256[:12]}_{uuid.uuid4().hex[:6]}"
                with scoped_connection(db_path) as wconn:
                    initialize_schema(wconn)
                    save_import_batch(
                        wconn,
                        import_id=batch_id,
                        filename=uploaded.name,
                        rows_total=len(parsed),
                        rows_valid=len(usable_up),
                        rows_excluded=len(parsed) - len(usable_up),
                        source_type=src_type,
                        channel_id=custom_channel,
                        payload_sha256=payload_sha256,
                    )
                    save_raw_rows(wconn, batch_id, uploaded.name, parsed, channel_id=custom_channel)
                    res_stats = save_records(wconn, batch_id, usable_up, channel_id=custom_channel)
                    export_live_parquet_snapshot(wconn, db_path=db_path)
                invalidate_db_watermark()
                st.sidebar.success(
                    f"Saved {res_stats['inserted']} new row(s); {res_stats['exact_duplicates']} exact replays; "
                    f"{res_stats['conflicting_duplicates']} conflict(s) logged."
                )

    with st.sidebar:
        st.divider()
        win_choice = st.selectbox(
            f"Verified {IST_DISPLAY_LABEL} Time Window",
            ["all", "1h", "6h", "12h", "24h", "7d", "30d", "custom"],
            index=0,
            key="time_window_select",
        )
        custom_start_ist = None
        custom_end_ist = None
        if win_choice == "custom":
            now_date_ist = now_ist().date()
            c_s = st.date_input("Start Date (IST)", value=now_date_ist, key="custom_win_start")
            c_e = st.date_input("End Date (IST)", value=now_date_ist, key="custom_win_end")
            custom_start_ist = datetime.combine(c_s, dt_time.min, tzinfo=DEFAULT_DISPLAY_TZ)
            custom_end_ist = datetime.combine(c_e, dt_time.max, tzinfo=DEFAULT_DISPLAY_TZ)

        st.divider()
        st.markdown("#### 🛑 Process Control & Kill Switch")
        if st.button("⏹ Stop All Processes", key="sb_stop_all_btn", width="stretch"):
            st.session_state["_user_stopped_trainer"] = True
            res_stop = stop_all_processes(
                terminate_self=False,
                kill_external_services=True,
                kill_web_servers=False,
                extra_fetcher=get_fetcher(db_path=db_path),
                reason="sidebar_stop_all",
            )
            st.warning(f"Stopped workers at {res_stop['timestamp_ist']}.")

        kill_armed = st.checkbox("Confirm Full Shutdown (Kill Switch)", value=False, key="sb_kill_confirm")
        if st.button("☢ KILL SWITCH (Close Software)", key="sb_kill_btn", disabled=not kill_armed, type="primary", width="stretch"):
            st.session_state["_user_stopped_trainer"] = True
            stop_all_processes(
                terminate_self=True,
                kill_external_services=True,
                kill_web_servers=True,
                extra_fetcher=get_fetcher(db_path=db_path),
                reason="sidebar_kill_switch",
            )
            st.session_state["platform_killed"] = True
            st.rerun()

    win_meta: dict[str, Any] = {"window": win_choice, "verified_available": True, "reason": None, "timezone": IST_DISPLAY_LABEL}
    if not raw_df.empty and win_choice != "all":
        raw_df, win_meta = filter_frame_by_ist_window(
            raw_df,
            window=win_choice,
            custom_start=custom_start_ist,
            custom_end=custom_end_ist,
        )

    if not raw_df.empty:
        data_hash = compute_dataframe_sha256(raw_df)
        cache_key = f"{source_label}:{win_choice}:{data_hash}"
        usable_df, issues_df, quality = _cached_validation(raw_df, cache_key)
        if workspace_nav == "📊 Statistical Research":
            analysis = _cached_full_analysis(usable_df, f"analysis:{cache_key}")
        else:
            analysis = {}
    else:
        usable_df = pd.DataFrame()
        issues_df = pd.DataFrame()
        quality = {
            "rows_uploaded": 0,
            "rows_usable": 0,
            "rows_excluded": 0,
            "quality_score": 0.0,
            "contiguous_segments": 0,
            "duplicate_periods_count": 0,
            "conflicting_duplicates_count": 0,
            "missing_periods_count": 0,
            "big_small_mismatches_count": 0,
            "invalid_colour_tokens_count": 0,
            "sort_method": "none",
        }
        analysis = {}

    render_apple_hero(
        title="WinGo Live AI & GPU Command Center",
        subtitle="YaarWin 30s Real-Time Sync · Next-1 & Next-5 Ensembles · Adaptive Markov Engine (IST +05:30)",
        active_dataset=source_label,
        record_count=int(quality.get("rows_usable", len(usable_df))),
        channel_label=channel_label,
        contiguous_segments=int(quality.get("contiguous_segments", 0)),
    )

    if win_choice != "all":
        if win_meta.get("verified_available"):
            s_lbl = win_meta.get("window_start_ist") or "-"
            e_lbl = win_meta.get("window_end_ist") or "-"
            st.caption(f"IST Window Active (`{win_choice}`): {s_lbl} -> {e_lbl} · Matched {len(raw_df):,} draw(s)")
        else:
            st.warning(f"Time window `{win_choice}` notice: {win_meta.get('reason', 'Filtered')}")

    if workspace_nav == "🎯 Live AI Command Home":
        render_live_command_home(
            usable_df,
            db_path=db_path,
            fetcher=get_fetcher(db_path=db_path),
            gpu_mode=selected_gpu_mode,
        )
        return

    if workspace_nav == "📡 Live Feed & Sources":
        render_live_feed_panel(db_path=db_path)
        return

    if workspace_nav == "🤖 24-Model AI & GPU Lab":
        render_model_benchmark_and_mlops(usable_df, db_path=db_path)
        return

    if workspace_nav == "⚙️ Parameters & Tuning":
        render_parameters_panel(db_path=db_path)
        return

    if workspace_nav == "🛡️ Operations & Kill Switch":
        render_operations_panel(db_path=db_path)
        return

    # Preserved Statistical & Analytical Research Workbench (10 Sub-Views)
    if usable_df.empty:
        st.info("No verified records match the active live channel / IST time window. Sync YaarWin or switch window to `all`.")
        return

    render_html(
        """
        <div style="background: linear-gradient(135deg, rgba(255, 255, 255, 0.95) 0%, rgba(245, 248, 255, 0.92) 100%);
                    backdrop-filter: blur(32px) saturate(180%); border: 1.5px solid rgba(0, 113, 227, 0.20);
                    border-radius: 20px; padding: 20px 24px; margin-bottom: 20px;
                    box-shadow: 0 8px 30px rgba(15, 23, 42, 0.06);">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;">
                <div>
                    <div style="display: inline-flex; align-items: center; gap: 6px; background: rgba(0, 113, 227, 0.10);
                                color: #0071E3; padding: 3px 12px; border-radius: 999px; font-size: 0.72rem; font-weight: 800;
                                letter-spacing: 0.05em; text-transform: uppercase; margin-bottom: 6px;">
                        <span style="width: 7px; height: 7px; border-radius: 50%; background: #0071E3; display: inline-block;"></span>
                        Empirical Rigor & Cryptographic Randomness Audit
                    </div>
                    <h2 style="margin: 0; font-size: 1.50rem; font-weight: 800; color: #0F172A; letter-spacing: -0.02em;">
                        📊 Advanced Statistical & Quantitative Research Observatory
                    </h2>
                    <p style="margin: 4px 0 0; font-size: 0.82rem; color: #64748B;">
                        Multiplicity-adjusted hypothesis testing, NIST randomness batteries, transition entropy, and temporal periodicity.
                    </p>
                </div>
            </div>
        </div>
        """
    )

    research_tabs = [
        "Overview",
        "Distributions",
        "Omission & NIST",
        "Sequences & Runs",
        "Temporal (IST)",
        "Advanced Chaos",
        "Holdout Stability",
        "Data Quality",
        "Dataset Vault",
        "Exports",
    ]
    selected_tab = st.radio(
        "Statistical & Diagnostic View",
        research_tabs,
        horizontal=True,
        key="research_tab_radio",
        label_visibility="collapsed",
    )

    if selected_tab == "Overview":
        render_overview(analysis, quality)
    elif selected_tab == "Distributions":
        render_distributions(usable_df, analysis)
    elif selected_tab == "Omission & NIST":
        render_trend_chart_tab(usable_df)
    elif selected_tab == "Sequences & Runs":
        render_sequences(usable_df, analysis)
    elif selected_tab == "Temporal (IST)":
        render_temporal(usable_df, analysis)
    elif selected_tab == "Advanced Chaos":
        render_advanced_analytics_tab(usable_df)
    elif selected_tab == "Holdout Stability":
        render_holdout_and_stability(usable_df)
    elif selected_tab == "Data Quality":
        render_data_quality(quality, issues_df, import_notes, usable_df)
    elif selected_tab == "Dataset Vault":
        render_dataset_management(db_path=db_path)
    elif selected_tab == "Exports":
        render_exports(usable_df, analysis, quality, source_label=source_label)


if __name__ == "__main__":
    main()
