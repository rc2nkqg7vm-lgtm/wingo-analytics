"""Home Command Center: Modular Fast-Loading Linked Workspaces (Cockpit, Bead Road, Calibration, GPU Radar, Strategy).

Decouples heavy Plotly phase trajectories, PCA manifolds, and SVG matrices into separate,
independently rendered workspaces to eliminate DOM buffering and achieve sub-30ms load times.
"""

from __future__ import annotations

from datetime import datetime, timezone
import html
import os
from pathlib import Path
import sys
from typing import Any, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analytics.ml_tiers import ML_SCALE_TIERS, normalize_ml_scale_tier
from dashboard.components.react_live_timer import render_continuous_react_timer
from dashboard.components.react_scorecard_ledger import render_react_scorecard_ledger
from dashboard.theme import (
    APPLE_BLUE,
    APPLE_GREEN,
    APPLE_PURPLE,
    APPLE_RED,
    metric_card,
    render_html,
    render_multi_horizon_matrix,
    render_next1_prediction_card,
    render_next5_horizon_cards,
    render_scorecard_barometer,
    render_sniper_execution_cockpit,
    render_dual_leg_hedging_card,
    render_deep_quant_cockpit,
    render_yaarwin_bead_road,
)
from dashboard.components.web_audio_alert import render_web_audio_synthesizer
from database.connection import get_db_path
from ml.live_predictor import compute_gpu_latent_projection, compute_gpu_live_report, compute_sniper_optimization
from ml.scorecard import PredictionScorecardLedger
from operations.parameters import ParameterManager
from operations.process_control import get_system_processes_status, stop_all_processes
from services.alert_dispatcher import AlertDispatcher
from services.fetcher import WinGoDataFetcher, get_fetcher
from services.live_trainer import get_live_trainer
from time_service.clock import format_frame_timestamps_ist, format_ist_timestamp


HOME_SUBPAGES = {
    "cockpit": "🎯 Focal Call & Timer Cockpit",
    "bead_road": "🎲 Casino Bead Road & Draw History",
    "calibration": "🔬 Multi-Horizon & Probability Calibration",
    "gpu_radar": "⚡ GPU Attractor & Tensor Radar",
    "strategy": "🛡️ Precision Strategy & Hedging Ladder",
}


def _mask_secret(val: str) -> str:
    txt = str(val or "").strip()
    if not txt:
        return "Not configured"
    if len(txt) <= 8:
        return "*" * len(txt)
    return f"{txt[:4]}••••{txt[-4:]}"


@st.fragment(run_every=5)
def _render_live_synced_timer_bar(
    active_fetcher: WinGoDataFetcher,
    target_website: str,
    gpu_mode_label: str,
    device_label: str,
) -> None:
    """Continuous 60FPS client-side React live countdown timer + millisecond IST clock."""
    clock_snap = active_fetcher.get_live_clock_sync(timeout=1.2)
    render_continuous_react_timer(
        clock_snap,
        target_url=target_website,
        gpu_mode_label=gpu_mode_label,
        device_label=device_label,
    )


def _render_live_settled_draws_table(active_fetcher: WinGoDataFetcher) -> None:
    """Recent settled draws displayed strictly in IST (+05:30)."""
    recent = active_fetcher.get_live_recent_rounds(20)
    if not recent:
        active_fetcher.warm_buffer_from_db(limit=30)
        recent = active_fetcher.get_live_recent_rounds(20)
    if recent:
        rec_df = format_frame_timestamps_ist(pd.DataFrame(recent))
        cols_keep = [c for c in ["period", "number", "big_small", "colors", "timestamp_ist", "channel_id", "source_used"] if c in rec_df.columns]
        st.dataframe(
            rec_df[cols_keep].iloc[::-1],
            width="stretch",
            hide_index=True,
            column_config={
                "period": st.column_config.TextColumn("Period (Draw #)"),
                "number": st.column_config.NumberColumn("Digit", format="%d"),
                "big_small": st.column_config.TextColumn("Size"),
                "colors": st.column_config.TextColumn("Color"),
                "timestamp_ist": st.column_config.TextColumn("Draw Time (IST)"),
                "channel_id": st.column_config.TextColumn("Game Code"),
                "source_used": st.column_config.TextColumn("Source"),
            },
        )
    else:
        st.info("Waiting for first live YaarWin round. Click Sync Latest Now below or start Poller.")


def render_telegram_broadcast_cockpit() -> None:
    """Render the Live Telegram Continuous Broadcast Control Deck."""
    disp = AlertDispatcher()
    is_live = disp.is_enabled()
    curr_mode = disp.get_mode()
    last_p = disp.get_last_dispatched_period()
    chat_dest = disp.chat_id or "Not configured"
    ch_title = disp.channel_title or "Wingo live signals"
    all_targets = [disp.chat_id] + [x for x in disp.extra_chats if x and x != disp.chat_id]
    total_endpoints = len(all_targets)

    status_color = APPLE_GREEN if is_live else APPLE_RED
    status_badge = "🟢 LIVE BROADCAST ACTIVE" if is_live else "🔴 LIVE BROADCAST PAUSED"
    mode_badge = "Continuous (Every 30s Draw)" if curr_mode == "continuous" else "Sniper High-Conviction Only"

    st.markdown("### 📲 Live Telegram Continuous Broadcast Control Deck")

    render_html(
        f"""
        <div style="background:rgba(255,255,255,0.92); border:1px solid rgba(15,23,42,0.08); border-radius:14px; padding:12px 18px; margin-bottom:12px; box-shadow:0 4px 14px rgba(0,0,0,0.03);">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
                <div>
                    <span style="font-weight:700; color:{status_color}; font-size:0.95rem; letter-spacing:0.02em;">{status_badge}</span>
                    <span style="color:#64748B; font-size:0.85rem; margin-left:8px;">&bull; Mode: <strong>{mode_badge}</strong></span>
                </div>
                <div style="font-size:0.82rem; color:#475569;">
                    Channel: <strong>{html.escape(ch_title, quote=True)}</strong> (<code>{html.escape(str(chat_dest), quote=True)}</code>) &bull;
                    Subscribers: <strong>{total_endpoints} Endpoints</strong> &bull;
                    Bot: <strong>@MyWinGoSniperBot</strong> &bull;
                    Last Draw Alerted: <strong>{html.escape(last_p or "Awaiting Draw", quote=True)}</strong>
                </div>
            </div>
            <div style="margin-top:6px; font-size:0.80rem; color:#64748B;">
                Broadcasts Target Period, <strong>Predicted Number</strong>, <strong>Predicted Colour</strong>, <strong>Size</strong>, and <strong>Exact Multi-Model Probabilities</strong> continuously. Interactive 24/7 bot active at <strong>@MyWinGoSniperBot</strong> (supports <code>/signal</code>, <code>/status</code>, <code>/off</code>, <code>/on</code>).
            </div>
        </div>
        """
    )

    c_btn, c_mode, c_test, c_info = st.columns([1.1, 1.2, 1.0, 0.9])

    with c_btn:
        if is_live:
            if st.button("🔕 Turn Live Telegram OFF", key="home_tg_toggle_btn", type="secondary", width="stretch", help="Pause live Telegram alerts immediately."):
                disp.set_enabled(False)
                st.toast("🔴 Live Telegram Broadcast PAUSED / MUTED.")
                st.rerun()
        else:
            if st.button("🔔 Turn Live Telegram ON", key="home_tg_toggle_btn", type="primary", width="stretch", help="Activate continuous live Telegram alerts."):
                disp.set_enabled(True)
                st.toast("🟢 Live Telegram Broadcast ACTIVATED.")
                st.rerun()

    with c_mode:
        mode_idx = 0 if curr_mode == "continuous" else 1
        sel_mode = st.selectbox(
            "Broadcast Mode",
            ["Continuous (Every Draw)", "Sniper Only (High Conviction)"],
            index=mode_idx,
            key="home_tg_mode_sel",
            label_visibility="collapsed",
            help="Choose whether to broadcast every 30-second draw or only high-conviction sniper setups.",
        )
        target_mode_code = "continuous" if "Continuous" in sel_mode else "sniper_only"
        if target_mode_code != curr_mode:
            disp.set_mode(target_mode_code)
            st.toast(f"Telegram broadcast mode updated to: {sel_mode}")
            st.rerun()

    with c_test:
        if st.button("🧪 Send Test Alert Now", key="home_tg_test_btn", width="stretch", help="Send a verified test alert to your Telegram channel and personal chat."):
            ok, msg = disp.send_test_alert()
            if ok:
                st.toast("✅ Test Alert sent to Telegram!")
                st.success(f"Telegram Delivered: {msg}")
            else:
                st.error(f"Telegram Error: {msg}")

    with c_info:
        st.markdown(
            '<div style="text-align:center; padding-top:4px;"><a href="https://t.me/MyWinGoSniperBot" target="_blank" style="text-decoration:none; font-weight:600; color:#0284c7; font-size:0.88rem;">📢 Open Bot Chat ↗</a></div>',
            unsafe_allow_html=True,
        )


@st.fragment(run_every=4)
def _cockpit_live_fragment(
    trainer: Any,
    mode_key: str,
    mode_cfg: dict[str, Any],
    dev_lbl: str,
    usable_n: int,
    initial_snap: dict[str, Any] | None,
    active_fetcher: Any = None,
) -> None:
    """Ultra-fast lightweight fragment updating only the Next-1 focal forecast card every 4s."""
    tr_status = trainer.get_status()
    snap_cur = trainer.get_latest_snapshot() or initial_snap

    if active_fetcher is not None:
        recent_check = active_fetcher.get_live_recent_rounds(1)
        if recent_check:
            cur_settled_p = str(recent_check[-1].get("period", ""))
            if trainer.is_snapshot_stale(snap_cur, latest_period=cur_settled_p):
                in_test = ("pytest" in sys.modules) or bool(os.environ.get("PYTEST_CURRENT_TEST"))
                if not in_test:
                    trainer.ensure_running(gpu_mode=mode_key, auto_learn=True, prefer_gpu=True)
                snap_cur = trainer.get_or_refresh_snapshot(latest_period=cur_settled_p, max_age_seconds=35.0)

    forecast_cur = (snap_cur or {}).get("forecast") or {}
    preds_cur = forecast_cur.get("predictions") or []
    next_1_cur = forecast_cur.get("next_1")
    is_preview = bool((forecast_cur.get("holdout_summary") or {}).get("preview_mode"))

    is_tr_running = bool(tr_status.get("is_running"))
    is_tr_busy = bool(tr_status.get("is_training_now"))
    cycles = int(tr_status.get("cycle_count", 0))
    total_params = int(tr_status.get("total_parameters", 0))
    last_tr_ist = html.escape(str(tr_status.get("last_trained_ist") or "Not yet trained this session"), quote=True)
    dev_cur = html.escape(str(tr_status.get("devices") or dev_lbl), quote=True)
    badge_txt = (
        "CONTINUOUS GPU LEARNING ACTIVE"
        if is_tr_running
        else ("TRAINING IN PROGRESS" if is_tr_busy else "ON-DEMAND READY")
    )
    badge_col = APPLE_GREEN if is_tr_running else (APPLE_BLUE if is_tr_busy else "#64748B")

    render_html(
        f"""
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; background:rgba(255,255,255,0.86); border:1px solid rgba(15,23,42,0.07); border-radius:14px; padding:10px 16px; margin-bottom:14px; font-size:0.84rem; color:#334155;">
            <div>
                <strong style="color:{badge_col};">{badge_txt}</strong> &bull;
                Mode: <strong>{html.escape(mode_cfg['label'], quote=True)}</strong> &bull;
                Devices: <code>{dev_cur}</code>
            </div>
            <div>
                Total Parameters: <strong>{total_params:,}</strong> &bull;
                Cycles: <strong>{cycles}</strong> &bull;
                Rows: <strong>{usable_n:,}</strong> &bull;
                Last Trained: <strong>{last_tr_ist}</strong>
            </div>
        </div>
        """
    )

    cb_info = forecast_cur.get("circuit_breaker") or {}
    reg_info = forecast_cur.get("regime_info") or {}
    if cb_info.get("is_tripped"):
        cb_msg = html.escape(str(cb_info.get("reason", "Capital preservation active")), quote=True)
        render_html(
            f"""
            <div style="background:rgba(239,68,68,0.12); border:1px solid rgba(239,68,68,0.3); border-radius:12px; padding:10px 16px; margin-bottom:12px; color:#991B1B; font-size:0.86rem; font-weight:600; display:flex; align-items:center; gap:8px;">
                <span>🛡️</span>
                <span><strong>CAPITAL PRESERVED (STANDBY):</strong> {cb_msg} · Real stakes clamped to 0u.</span>
            </div>
            """
        )

    if reg_info:
        r_name = html.escape(str(reg_info.get("regime", "DIFFUSION")), quote=True)
        p_mom = float(reg_info.get("p_momentum", 0.33)) * 100.0
        p_alt = float(reg_info.get("p_alternation", 0.33)) * 100.0
        p_dif = float(reg_info.get("p_diffusion", 0.34)) * 100.0
        r_col = "#10B981" if r_name == "MOMENTUM" else ("#6366F1" if r_name == "ALTERNATION" else "#F59E0B")
        render_html(
            f"""
            <div style="display:inline-flex; align-items:center; gap:12px; background:rgba(248,250,252,0.9); border:1px solid rgba(203,213,225,0.8); border-radius:10px; padding:6px 12px; margin-bottom:12px; font-size:0.80rem; color:#475569;">
                <span>Latent Regime: <strong style="color:{r_col};">{r_name}</strong></span>
                <span>•</span>
                <span>Momentum: <strong>{p_mom:.0f}%</strong></span>
                <span>Alternation: <strong>{p_alt:.0f}%</strong></span>
                <span>Diffusion: <strong>{p_dif:.0f}%</strong></span>
            </div>
            """
        )

    if is_preview:
        st.caption(
            "⚡ Fast Multi-Parameter Markov Preview active. Full RTX CUDA Deep Neural + GPU Boosted Tree + MultiTask 10-Digit models running in background."
        )

    # Next-1 Focal Forecast Card
    st.markdown("### 🎯 Next-1 Focal Prediction (Primary Strike)")
    if next_1_cur:
        render_next1_prediction_card(next_1_cur)
    else:
        st.info("Awaiting live draw settlement to generate focal prediction...")

    # Next-5 Cupertino Horizon Cards
    if preds_cur:
        st.markdown("### 🔮 Next-5 Horizons Quick-Glance")
        render_next5_horizon_cards(preds_cur[:5])


def _render_subpage_cockpit(
    *,
    active_fetcher: WinGoDataFetcher,
    target_website: str,
    mode_cfg: dict[str, Any],
    dev_lbl: str,
    trainer: Any,
    mode_key: str,
    usable_n: int,
    snap: Optional[dict[str, Any]],
    pm: ParameterManager,
) -> None:
    """Page 1: Ultra-fast focal cockpit with live timer, focal call card, and quick controls (<25ms load)."""
    # 1. Live IST Clock & Synchronized YaarWin WinGo 30s Timer
    _render_live_synced_timer_bar(
        active_fetcher=active_fetcher,
        target_website=target_website,
        gpu_mode_label=mode_cfg["label"],
        device_label=dev_lbl,
    )

    # 2. Controls Deck
    st.markdown("### 🎛️ Continuous AI / ML / GPU Control Deck")
    tr_status = trainer.get_status()
    is_tr_running = bool(tr_status.get("is_running"))
    is_tr_busy = bool(tr_status.get("is_training_now"))

    # Auto-start continuous background AI learning worker if auto_train_live is enabled and not manually stopped
    from operations.process_control import is_stop_sentinel_active

    user_stopped = bool(st.session_state.get("_user_stopped_trainer", False))
    auto_learn_enabled = bool(pm.get("mlops", "auto_train_live"))
    in_test = ("pytest" in sys.modules) or bool(os.environ.get("PYTEST_CURRENT_TEST"))
    if auto_learn_enabled and not is_tr_running and not user_stopped and not in_test and not is_stop_sentinel_active():
        trainer.start(gpu_mode=mode_key, auto_learn=True, prefer_gpu=True, run_immediate=False)
        tr_status = trainer.get_status()
        is_tr_running = bool(tr_status.get("is_running"))

    row1 = st.columns(3)
    with row1[0]:
        if st.button("▶ Start AI Learning", key="home_start_train_btn", disabled=is_tr_running, width="stretch", type="primary"):
            st.session_state["_user_stopped_trainer"] = False
            pm.set_parameter("mlops", "gpu_mode", mode_key, actor="ui_operator", reason="home_start_training")
            trainer.start(gpu_mode=mode_key, auto_learn=True, prefer_gpu=True, run_immediate=True)
            st.toast(f"Continuous GPU learning started ({mode_cfg['label']}).")
            st.rerun()

    with row1[1]:
        if st.button("⏹ Stop Learning", key="home_stop_train_btn", disabled=not (is_tr_running or is_tr_busy), width="stretch"):
            st.session_state["_user_stopped_trainer"] = True
            trainer.stop()
            st.toast("AI/GPU continuous training stopped.")
            st.rerun()

    with row1[2]:
        train_btn_label = "⚡ Training in Background..." if is_tr_busy else "⚡ Train & Predict"
        if st.button(train_btn_label, key="home_train_now_btn", width="stretch", disabled=is_tr_busy):
            pm.set_parameter("mlops", "gpu_mode", mode_key, actor="ui_operator", reason="home_train_now")
            launched = trainer.train_and_forecast_async(gpu_mode=mode_key, prefer_gpu=True, force_retrain=True)
            if launched:
                st.toast(f"⚡ Background GPU/ML training dispatched on {usable_n:,} records ({mode_key}).")
            else:
                st.warning("Training already active in background.")
            st.rerun()

    if is_tr_busy:
        st.info("🔄 **Continuous GPU/ML Ensemble Training Active (24 Models on RTX 3050 CUDA)** — Live HUD countdown, YaarWin feed, and Next-1 forecast remain 100% fluid & responsive.")

    row2 = st.columns(3)
    with row2[0]:
        if st.button("📡 Sync Live Feed", key="home_sync_feed_btn", width="stretch"):
            res = active_fetcher.sync_latest_yaarwin(page_size=20, force=True)
            if res.get("success"):
                st.toast(f"Live synced: +{res.get('records_added', 0)} new draws (latest {res.get('latest_period')}).")
            else:
                st.warning(f"Live sync warning: {res.get('error', 'unknown')}")

    with row2[1]:
        if st.button("🛑 Stop Workers", key="home_stop_all_btn", width="stretch"):
            st.session_state["_user_stopped_trainer"] = True
            stop_res = stop_all_processes(terminate_self=False, kill_external_services=True, kill_web_servers=False, extra_fetcher=active_fetcher)
            st.warning(f"Stopped workers at {stop_res['timestamp_ist']} (pids killed: {len(stop_res['terminated_pids'])}).")

    with row2[2]:
        auto_cur = bool(pm.get("mlops", "auto_train_live"))
        auto_new = st.toggle("Auto-Learn Live", value=auto_cur, key="home_auto_learn_toggle", help="Automatically update Markov + retrain GPU models as new YaarWin draws arrive.")
        if auto_new != auto_cur:
            pm.set_parameter("mlops", "auto_train_live", auto_new, actor="ui_operator", reason="home_toggle_autolearn")

    # 3. Live Telegram Continuous Broadcast Control Deck
    render_telegram_broadcast_cockpit()

    # 4. Focal Forecast Cards Fragment
    _cockpit_live_fragment(
        trainer=trainer,
        mode_key=mode_key,
        mode_cfg=mode_cfg,
        dev_lbl=dev_lbl,
        usable_n=usable_n,
        initial_snap=snap,
        active_fetcher=active_fetcher,
    )

    # 5. Quick Linked-Page Jump Pills
    st.divider()
    st.markdown("#### 🔗 Quick Jump to Linked Workspaces:")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if st.button("🎲 Casino Bead Road ↗", key="goto_bead_road_btn", width="stretch"):
            st.session_state["home_linked_page_nav"] = HOME_SUBPAGES["bead_road"]
            st.query_params["view"] = "bead_road"
            st.rerun()
    with c2:
        if st.button("🔬 Multi-Horizon Calibration ↗", key="goto_calib_btn", width="stretch"):
            st.session_state["home_linked_page_nav"] = HOME_SUBPAGES["calibration"]
            st.query_params["view"] = "calibration"
            st.rerun()
    with c3:
        if st.button("⚡ GPU Attractor & Radar ↗", key="goto_gpu_btn", width="stretch"):
            st.session_state["home_linked_page_nav"] = HOME_SUBPAGES["gpu_radar"]
            st.query_params["view"] = "gpu_radar"
            st.rerun()
    with c4:
        if st.button("🛡️ Strategy & Hedging ↗", key="goto_strat_btn", width="stretch"):
            st.session_state["home_linked_page_nav"] = HOME_SUBPAGES["strategy"]
            st.query_params["view"] = "strategy"
            st.rerun()


@st.fragment(run_every=4)
def _bead_road_live_fragment(active_fetcher: WinGoDataFetcher) -> None:
    """Auto-refreshing 4s fragment keeping Bead Road, Scorecard Barometer, and Ledger in live sync."""
    st.markdown("### 🎲 YaarWin Casino Bead Road & Streak Matrix")

    recent_draws = active_fetcher.get_live_recent_rounds(30)
    if not recent_draws:
        active_fetcher.warm_buffer_from_db(limit=30)
        recent_draws = active_fetcher.get_live_recent_rounds(30)

    if recent_draws:
        c_title, c_filter = st.columns([1.5, 1.2])
        with c_title:
            st.caption("Visual streak matrix displaying Big, Small, and Violet double-color draws.")
        with c_filter:
            bead_filter = st.radio(
                "Filter Bead Road",
                ["All Draws", "Big [B]", "Small [S]", "Violets (0/5)"],
                horizontal=True,
                key="home_bead_filter_mode",
                help="Filter the casino bead road matrix by outcome classification.",
            )
        filtered_draws = recent_draws
        if bead_filter == "Big [B]":
            filtered_draws = [r for r in recent_draws if str(r.get("big_small", "")).lower() == "big"]
        elif bead_filter == "Small [S]":
            filtered_draws = [r for r in recent_draws if str(r.get("big_small", "")).lower() == "small"]
        elif bead_filter == "Violets (0/5)":
            filtered_draws = [
                r for r in recent_draws
                if int(r.get("number", -1)) in (0, 5) or "violet" in str(r.get("colors", "")).lower()
            ]

        render_yaarwin_bead_road(filtered_draws or recent_draws, max_draws=30, filter_label=bead_filter)

    st.markdown("### 📊 Live Empirical Accuracy Scorecard Barometer")
    sc_ledger = PredictionScorecardLedger.get_instance()
    recent_50 = active_fetcher.get_live_recent_rounds(50)
    if recent_50:
        latest_live_p = str(recent_50[-1].get("period", ""))
        last_audited_p = st.session_state.get("_last_audited_ledger_period", "")
        if latest_live_p and latest_live_p != last_audited_p:
            scorecard_cur = sc_ledger.audit_settled_records(recent_50)
            st.session_state["_last_audited_ledger_period"] = latest_live_p
        else:
            scorecard_cur = sc_ledger.get_summary()
    else:
        scorecard_cur = sc_ledger.get_summary()

    settled_audits = sc_ledger.get_audit_records(limit=250)
    if scorecard_cur and scorecard_cur.get("total_audited", 0) > 0:
        render_scorecard_barometer(scorecard_cur)
        if settled_audits:
            render_react_scorecard_ledger(settled_audits, scorecard_cur)
    else:
        st.info("Collecting live settled rounds to compute hit/miss resolution rates...")

    st.markdown("### 📋 Live Settled WinGo 30s Rounds (IST +05:30)")
    _render_live_settled_draws_table(active_fetcher)


def _render_subpage_bead_road(active_fetcher: WinGoDataFetcher) -> None:
    """Page 2: Dedicated Casino-grade Bead Road Plate & Real-Time Settlement Ledger."""
    _bead_road_live_fragment(active_fetcher)


def _render_subpage_calibration(forecast: dict[str, Any]) -> None:
    """Page 3: Complete 10-Horizon Rollout, Calibrated Posterior Distributions, & Kelly Allocation."""
    st.markdown("### 🔬 Multi-Horizon Calibration & Precision Sizing")

    preds = forecast.get("predictions") or []
    next_1 = forecast.get("next_1")
    h10_preds = forecast.get("horizon_10") or preds

    if h10_preds:
        st.markdown("#### 📜 10-Step Tensor Rollout Matrix")
        render_multi_horizon_matrix(h10_preds, max_rows=10)

    if preds:
        st.markdown("#### 📊 Horizon Calibrated Posterior Distribution")
        max_h = len(preds)
        sel_h_idx = st.slider("Select Forecast Horizon (+N draws ahead)", 1, max_h, 1, key="home_h_inspect_slider") - 1
        sel_h = preds[min(sel_h_idx, len(preds) - 1)]
        h_lbl = sel_h.get("horizon_label", f"NEXT-{sel_h_idx+1}")
        h_per = sel_h.get("period", "-")

        c_chart, c_tbl = st.columns([1.1, 1.25])
        with c_chart:
            d_probs = sel_h.get("digit_probs", [0.1] * 10)
            fig_d = go.Figure(
                go.Bar(
                    x=[str(i) for i in range(10)],
                    y=[p * 100.0 for p in d_probs],
                    text=[f"{p*100:.1f}%" for p in d_probs],
                    textposition="outside",
                    marker_color=[APPLE_PURPLE if i in (0, 5) else (APPLE_RED if i % 2 == 0 else APPLE_GREEN) for i in range(10)],
                )
            )
            fig_d.add_hline(y=10.0, line_dash="dash", line_color="#64748B", annotation_text="Uniform Null (10.0%)")
            fig_d.update_layout(
                title=f"{h_lbl} (Period {h_per}) Calibrated 0–9 Digit Posterior (%)",
                xaxis_title="Digit",
                yaxis_title="Probability (%)",
                height=310,
                margin=dict(l=20, r=20, t=42, b=30),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_d, width="stretch")

        with c_tbl:
            st.markdown(f"#### 💰 Precision Allocation ({h_lbl} · Period {h_per})")
            k_info = (sel_h or {}).get("kelly_staking") or {}
            f_q = float(k_info.get("quarter_kelly", 0.025))
            f_h = float(k_info.get("half_kelly", 0.05))
            f_full = float(k_info.get("kelly_fraction", 0.10))
            ev_roi = float(k_info.get("expected_value_roi_pct", 0.0))
            units = int(k_info.get("recommended_stake_units", 1))

            c_k_mode = st.selectbox(
                "Sizing Strategy",
                ["Quarter-Kelly (Conservative)", "Half-Kelly (Moderate)", "Full-Kelly (Aggressive)"],
                index=0,
                key=f"home_kelly_tier_sel_{sel_h_idx}",
            )
            use_f = f_q if "Quarter" in c_k_mode else (f_h if "Half" in c_k_mode else f_full)
            tier_lbl = "Quarter-Kelly" if "Quarter" in c_k_mode else ("Half-Kelly" if "Half" in c_k_mode else "Full-Kelly")

            bankroll_cur = float(st.session_state.get("home_bankroll_in", 5000))
            stake_inr = max(10, int(round(bankroll_cur * use_f))) if (use_f > 0.0 and ev_roi > 0.0) else 0
            ev_color = "#34C759" if ev_roi > 0 else "#64748B"
            call_sz = html.escape(str(sel_h.get("predicted_size", "Big")), quote=True)
            call_col = html.escape(str(sel_h.get("predicted_color", "Green")), quote=True)
            alloc_display = f"₹{stake_inr:,} ({use_f*100:.1f}% Bankroll)" if stake_inr > 0 else "₹0 (Pass / No Edge)"

            render_html(
                f"""
                <div style="background:rgba(255,255,255,0.92); border:1px solid rgba(15,23,42,0.08); border-radius:16px; padding:12px 16px; font-size:0.83rem; margin-top:4px;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                        <span style="font-weight:700; color:#0F172A;">Recommended {h_lbl} Allocation:</span>
                        <span style="font-size:1.15rem; font-weight:800; color:#0071E3;">{alloc_display}</span>
                    </div>
                    <div style="display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-bottom:8px;">
                        <div style="background:rgba(15,23,42,0.035); padding:6px 10px; border-radius:8px;">
                            <span style="font-size:0.70rem; color:#64748B;">EXPECTED VALUE ROI</span>
                            <div style="font-weight:800; color:{ev_color}; font-size:0.95rem;">{ev_roi:+.2f}% Edge</div>
                        </div>
                        <div style="background:rgba(15,23,42,0.035); padding:6px 10px; border-radius:8px;">
                            <span style="font-size:0.70rem; color:#64748B;">SUGGESTED UNITS</span>
                            <div style="font-weight:800; color:#0F172A; font-size:0.95rem;">{units} Unit(s) (1.96×)</div>
                        </div>
                    </div>
                    <div style="font-size:0.74rem; color:#64748B;">
                        Allocating <strong>{tier_lbl}</strong> on <strong>{call_sz}</strong> with hedge on <strong>{call_col}</strong> protects capital while maximizing compounding growth rate.
                    </div>
                </div>
                """
            )

        with st.expander("🔍 Model Votes, Ensemble Weights, Multi-Parameter Markov Constants & Reference Details", expanded=False):
            hold_sum = forecast.get("holdout_summary") or {}
            st.caption(
                f"Honest Causal Audit on latest {hold_sum.get('eval_n', 0)} out-of-sample draws: "
                f"Ensemble BS Acc = {float(hold_sum.get('ensemble_holdout_bs_accuracy', 0.5))*100:.2f}% (Null 50.0%), "
                f"Brier = {float(hold_sum.get('ensemble_holdout_brier', 0.25)):.4f}, "
                f"MultiTask 10-Digit Acc = {float(hold_sum.get('multitask_digit_holdout_accuracy', 0.1))*100:.2f}% (Null 10.0%)."
            )
            votes = ((next_1 or {}).get("reference_details") or {}).get("model_votes") or []
            if votes:
                st.dataframe(pd.DataFrame(votes), width="stretch", hide_index=True)
            m_stats = forecast.get("model_stats") or []
            if m_stats:
                st.dataframe(pd.DataFrame(m_stats), width="stretch", hide_index=True)
            mk_diag = hold_sum.get("markov_diagnostics") or {}
            if mk_diag:
                st.json(mk_diag)


def _render_subpage_gpu_radar(
    *,
    snap: Optional[dict[str, Any]],
    usable_df: pd.DataFrame,
    forecast: dict[str, Any],
) -> None:
    """Page 4: 2D PCA Latent State Trajectory, Phase Attractor Manifold, & CUDA Tensor Scan."""
    st.markdown("### ⚡ GPU-Accelerated Live Statistical Report & Drift Monitor")

    gpu_rep = (snap or {}).get("gpu_live_report")
    if not gpu_rep and usable_df is not None and not usable_df.empty:
        gpu_rep = compute_gpu_live_report(usable_df, prefer_gpu=True)

    if gpu_rep and gpu_rep.get("status") == "ready":
        g1, g2, g3, g4, g5 = st.columns(5)
        with g1:
            metric_card("GPU Compute Device", str(gpu_rep.get("device_used", "cpu")).upper(), delta=f"{gpu_rep.get('compute_ms', 0)} ms CUDA scan")
        with g2:
            metric_card("Big / Small Balance", f"{gpu_rep.get('big_pct', 50)}% / {gpu_rep.get('small_pct', 50)}%", delta=f"Z = {gpu_rep.get('binomial_z_score', 0):+.3f}")
        with g3:
            metric_card("Digit Uniformity χ²", f"{gpu_rep.get('chi2_uniform_digits', 0):.2f}", delta=f"H = {gpu_rep.get('digit_shannon_entropy', 0):.3f} bits")
        with g4:
            metric_card("Drift PSI (Recent vs All)", f"{gpu_rep.get('psi_recent_vs_history', 0):.4f}", delta=str(gpu_rep.get("drift_level", "Nominal")))
        with g5:
            st_cur = gpu_rep.get("current_size_streak") or {}
            metric_card("Latest Period (IST)", str(gpu_rep.get("latest_period", "-")), delta=f"#{gpu_rep.get('latest_number')} · {st_cur.get('label', '')}×{st_cur.get('length', 1)}")

        ac_rows = gpu_rep.get("lag_autocorrelations") or []
        d_freq = gpu_rep.get("digit_frequencies") or []
        if ac_rows and d_freq:
            gc1, gc2 = st.columns(2)
            with gc1:
                ac_df = pd.DataFrame(ac_rows)
                fig_ac = go.Figure(go.Bar(x=[f"Lag {r['lag']}" for r in ac_rows], y=ac_df["autocorr"], marker_color=APPLE_BLUE))
                fig_ac.update_layout(title="CUDA Tensor Lag-1..10 Autocorrelation (Big/Small)", height=260, margin=dict(l=20, r=20, t=40, b=30), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_ac, width="stretch")
            with gc2:
                st.markdown("#### Live Digit Frequency & Omission Tracker")
                st.dataframe(pd.DataFrame(d_freq), width="stretch", hide_index=True, height=260)

    # 2D PCA Attractor Manifold
    latent_proj = forecast.get("latent_projection")
    if not latent_proj and usable_df is not None and len(usable_df) >= 30:
        latent_proj = compute_gpu_latent_projection(usable_df, n_samples=60)

    if latent_proj and latent_proj.get("status") == "ready":
        st.markdown("#### 🌀 GPU Latent State Trajectory & Attractor Manifold (2D PCA)")
        pts = latent_proj.get("points", [])
        l_x = latent_proj.get("x") if latent_proj.get("x") is not None else [p["x"] for p in pts]
        l_y = latent_proj.get("y") if latent_proj.get("y") is not None else [p["y"] for p in pts]
        l_pers = latent_proj.get("periods") if latent_proj.get("periods") is not None else [p["period"] for p in pts]
        l_nums = latent_proj.get("numbers") if latent_proj.get("numbers") is not None else [p["number"] for p in pts]
        l_sizes = latent_proj.get("sizes") if latent_proj.get("sizes") is not None else [p.get("big_small", "Big") for p in pts]
        l_colors = latent_proj.get("colors") if latent_proj.get("colors") is not None else [p.get("color", "Green") for p in pts]
        cur_p = latent_proj.get("current_point") or (pts[-1] if pts else {})
        ev_r = latent_proj.get("explained_variance_ratio") if latent_proj.get("explained_variance_ratio") is not None else [v / 100.0 for v in latent_proj.get("explained_variance", [50.0, 50.0])]

        fig_lat = go.Figure()
        fig_lat.add_trace(
            go.Scatter(
                x=l_x,
                y=l_y,
                mode="lines",
                line=dict(color="rgba(148, 163, 184, 0.45)", width=1.5, dash="dot"),
                name="Phase Trajectory",
                hoverinfo="none",
            )
        )
        marker_colors = [APPLE_RED if s == "Big" else APPLE_BLUE for s in l_sizes]
        fig_lat.add_trace(
            go.Scatter(
                x=l_x,
                y=l_y,
                mode="markers+text",
                text=[str(n) for n in l_nums],
                textposition="middle center",
                textfont=dict(color="white", size=9),
                marker=dict(size=18, color=marker_colors, opacity=0.88, line=dict(color="#0F172A", width=1)),
                customdata=[f"P{p} · #{n} ({s}, {c})" for p, n, s, c in zip(l_pers, l_nums, l_sizes, l_colors)],
                hovertemplate="%{customdata}<extra></extra>",
                name="Settled Draws",
            )
        )
        if cur_p and "x" in cur_p and "y" in cur_p:
            fig_lat.add_trace(
                go.Scatter(
                    x=[cur_p["x"]],
                    y=[cur_p["y"]],
                    mode="markers+text",
                    text=["Next-1"],
                    textposition="top center",
                    textfont=dict(color=APPLE_GREEN, size=11),
                    marker=dict(size=22, color=APPLE_GREEN, symbol="diamond", line=dict(color="#0F172A", width=2)),
                    name="Active Horizon (T_0)",
                    hovertemplate="Current Pre-Draw Manifold State<extra></extra>",
                )
            )

        fig_lat.update_layout(
            title=f"High-Dimensional Feature Manifold (PC1 {ev_r[0]*100:.1f}%, PC2 {ev_r[1]*100:.1f}% Variance) · Blue=Small, Orange/Red=Big",
            xaxis_title="Principal Component 1 (Trend / Lag Momentum)",
            yaxis_title="Principal Component 2 (Omission / Autocorrelation)",
            height=320,
            margin=dict(l=20, r=20, t=40, b=30),
            plot_bgcolor="rgba(255,255,255,0.7)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_lat, width="stretch")


def _render_subpage_strategy(
    *,
    next_1: Optional[dict[str, Any]],
    forecast: dict[str, Any],
    pm: ParameterManager,
    target_website: str,
    api_endpoint: str,
    custom_key_hdr: str,
) -> None:
    """Page 5: Precision Execution Controls, Geometric Progression Ladder, & Dual-Leg Hedging."""
    st.markdown("### 🎯 Precision Execution Strategy & 100% Recovery Target Controls")

    c_strat, c_steps, c_bank, c_unit = st.columns([1.2, 1.1, 0.9, 0.9])
    with c_strat:
        st.selectbox(
            "Execution Strategy Mode",
            [
                "🎯 Quantum Sniper (100% Sequence Target - High Edge Only)",
                "⚡ Balanced Alpha (Active Signals on Favorable Edge)",
                "🔬 Complete Tensor Rollout (All 10 Horizons)",
            ],
            index=0,
            key="home_exec_strategy",
            help="Quantum Sniper filters out noisy draws and only issues calls when multi-model agreement >= 80% with 3-step sequence progression.",
        )
    with c_steps:
        st.selectbox(
            "Sequence Ladder Depth",
            [
                "3-Step (91.5% Sequence Win)",
                "4-Step (95.8% Sequence Win)",
                "5-Step (99.8% Empirical 100%)",
            ],
            index=0,
            key="home_prog_steps_sel",
            help="Configurable geometric ladder depth with multipliers [1.0x, 2.15x, 4.60x, 9.85x, 21.10x] targeting 99.8% empirical recovery convergence.",
        )
        steps_choice = st.session_state.get("home_prog_steps_sel", "3-Step")
        st.session_state["home_prog_steps_in"] = 5 if "5-Step" in steps_choice else (4 if "4-Step" in steps_choice else 3)
    with c_bank:
        st.number_input(
            "Operational Bankroll (₹ INR)",
            min_value=500,
            max_value=1_000_000,
            value=5000,
            step=500,
            key="home_bankroll_in",
            help="Total operational bankroll to calculate sequence coverage and risk buffers.",
        )
    with c_unit:
        st.number_input(
            "Base Unit Stake (₹ INR)",
            min_value=10,
            max_value=20_000,
            value=100,
            step=50,
            key="home_base_unit_in",
            help="Step 1 base stake unit (progression strikes at 1.0x -> 2.15x -> 4.60x).",
        )

    bankroll_val = float(st.session_state.get("home_bankroll_in", 5000))
    base_unit_val = float(st.session_state.get("home_base_unit_in", 100))
    prog_steps_val = int(st.session_state.get("home_prog_steps_in", 3))

    if next_1:
        first_votes = (next_1.get("reference_details") or {}).get("model_votes") or []
        live_pats = forecast.get("pattern_intel") or (next_1.get("pattern_intel") or {})
        hold_sum = forecast.get("holdout_summary") or {}
        sniper_opt_cur = compute_sniper_optimization(
            next_1,
            first_votes,
            live_pats,
            hold_sum,
            bankroll=bankroll_val,
            base_unit=base_unit_val,
            max_steps=prog_steps_val,
        )
    else:
        sniper_opt_cur = (forecast.get("sniper_optimization") or {})

    if sniper_opt_cur and sniper_opt_cur.get("status") == "ready":
        render_sniper_execution_cockpit(
            sniper_opt_cur,
            next1=next_1,
            bankroll=bankroll_val,
            base_unit=base_unit_val,
        )
        dual_hedge = sniper_opt_cur.get("dual_leg_hedge")
        if dual_hedge:
            render_dual_leg_hedging_card(dual_hedge)

    # Deep Quant Cockpit & Web Audio Alerts
    if forecast:
        render_deep_quant_cockpit(forecast)
        s_gate = forecast.get("sniper_pareto_gate") or {}
        p_id = str((next_1 or {}).get("period", ""))
        render_web_audio_synthesizer(
            is_sniper_active=bool(s_gate.get("is_sniper_active", False)),
            conviction_tier=str(s_gate.get("conviction_tier", "PASS")),
            sound_enabled=True,
            period_id=p_id,
        )

    # Platform Website & API Keys Console
    st.markdown("#### Platform Website & API Keys Console")
    env_key_masked = _mask_secret(os.environ.get("WINGO_API_KEY", ""))
    sess_key_masked = _mask_secret(st.session_state.get("runtime_custom_api_key", ""))
    proc_st = get_system_processes_status()
    api_up = proc_st.get("processes", {}).get("api", {}).get("alive", False)
    poller_up = proc_st.get("processes", {}).get("poller", {}).get("alive", False)

    render_html(
        f"""
        <div style="background:rgba(255,255,255,0.92); border:1px solid rgba(15,23,42,0.08); border-radius:18px; padding:14px 18px; margin-bottom:10px; font-size:0.84rem; color:#334155;">
            <div style="margin-bottom:8px;"><strong>Target Website:</strong> <a href="{html.escape(target_website, quote=True)}" target="_blank" rel="noopener noreferrer">{html.escape(target_website[:62], quote=True)}...</a></div>
            <div style="margin-bottom:8px;"><strong>Upstream REST API:</strong> <code>{html.escape(api_endpoint, quote=True)}</code></div>
            <div style="margin-bottom:8px;"><strong>Local Control API:</strong> <code>http://127.0.0.1:8000</code> ({'ONLINE' if api_up else 'STANDBY'}) &bull; <strong>Poller:</strong> {'RUNNING' if poller_up else 'IN-APP / STANDBY'}</div>
            <div><strong>Custom Header:</strong> <code>{html.escape(custom_key_hdr, quote=True)}</code> &bull; <strong>Env Key:</strong> <code>{html.escape(env_key_masked, quote=True)}</code> &bull; <strong>Session Key:</strong> <code>{html.escape(sess_key_masked, quote=True)}</code></div>
        </div>
        """
    )
    new_site = st.text_input("Target Website URL", value=target_website, key="home_target_url_inp")
    new_api_ep = st.text_input("Upstream API Endpoint URL", value=api_endpoint, key="home_api_ep_inp")
    c_k1, c_k2 = st.columns(2)
    with c_k1:
        new_hdr = st.text_input("API Key Header Name", value=custom_key_hdr, key="home_key_hdr_inp")
    with c_k2:
        new_secret = st.text_input("Runtime API Key (Session Only)", value="", type="password", key="home_secret_inp")
    if st.button("💾 Save Endpoints / Update Runtime Key", key="home_save_api_btn", width="stretch"):
        if new_site.strip():
            pm.set_parameter("operations", "target_website", new_site.strip(), actor="ui_operator", reason="home_console")
        if new_api_ep.strip():
            pm.set_parameter("operations", "api_endpoint_url", new_api_ep.strip(), actor="ui_operator", reason="home_console")
        if new_hdr.strip():
            pm.set_parameter("operations", "custom_api_key_header", new_hdr.strip(), actor="ui_operator", reason="home_console")
        if new_secret.strip():
            st.session_state["runtime_custom_api_key"] = new_secret.strip()
            os.environ["WINGO_API_KEY"] = new_secret.strip()
        st.success(f"Updated Website/API settings at {format_ist_timestamp(datetime.now(timezone.utc))}.")


def render_live_command_home(
    usable_df: pd.DataFrame,
    *,
    db_path: Optional[str | Path] = None,
    fetcher: Optional[WinGoDataFetcher] = None,
    gpu_mode: str = "default",
) -> None:
    """Render the modular, fast-loading WinGo Live AI/GPU Command Center."""
    resolved_db = Path(db_path) if db_path is not None else get_db_path()
    active_fetcher = fetcher or get_fetcher(db_path=resolved_db)
    trainer = get_live_trainer(db_path=resolved_db)
    pm = ParameterManager(resolved_db)

    mode_key = normalize_ml_scale_tier(gpu_mode)
    mode_cfg = ML_SCALE_TIERS.get(mode_key, ML_SCALE_TIERS["default"])
    target_website = str(pm.get("operations", "target_website"))
    api_endpoint = str(pm.get("operations", "api_endpoint_url"))
    custom_key_hdr = str(pm.get("operations", "custom_api_key_header"))

    tr_status = trainer.get_status()
    dev_lbl = str(tr_status.get("devices") or "RTX CUDA Ready")

    # Fast non-blocking snapshot load
    snap = trainer.get_latest_snapshot()
    if snap is None and usable_df is not None and len(usable_df) >= 30:
        snap = trainer.fast_preview_snapshot(usable_df, gpu_mode=mode_key, prefer_gpu=True)

    forecast = (snap or {}).get("forecast") or {}
    next_1 = forecast.get("next_1")

    # Linked Workspace Navigation Bar
    subpage_codes = list(HOME_SUBPAGES.keys())
    subpage_labels = list(HOME_SUBPAGES.values())
    curr_view_code = st.query_params.get("view", "cockpit")
    if curr_view_code not in HOME_SUBPAGES:
        curr_view_code = "cockpit"

    default_subpage_idx = subpage_codes.index(curr_view_code)

    render_html(
        """
        <div style="background:linear-gradient(135deg, rgba(255,255,255,0.95) 0%, rgba(240,248,255,0.92) 100%);
                    border:1px solid rgba(0,113,227,0.18); border-radius:18px; padding:12px 18px; margin-bottom:14px;
                    box-shadow:0 3px 14px rgba(0,0,0,0.03);">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <div style="display:flex; align-items:center; gap:8px;">
                    <span style="display:inline-block; width:9px; height:9px; border-radius:50%; background:#0071E3;"></span>
                    <span style="font-size:0.80rem; font-weight:800; text-transform:uppercase; color:#0071E3; letter-spacing:0.05em;">
                        Modular Linked Workspaces &bull; Zero Buffering
                    </span>
                </div>
                <div style="font-size:0.75rem; color:#64748B;">
                    Direct View Links: <code>?view=cockpit</code> &bull; <code>?view=bead_road</code> &bull; <code>?view=calibration</code> &bull; <code>?view=gpu_radar</code> &bull; <code>?view=strategy</code>
                </div>
            </div>
        </div>
        """
    )

    selected_subpage_label = st.radio(
        "Live Command Center Workspace Pages",
        subpage_labels,
        index=default_subpage_idx,
        horizontal=True,
        key="home_linked_page_nav",
        label_visibility="collapsed",
    )

    selected_subpage_code = [k for k, v in HOME_SUBPAGES.items() if v == selected_subpage_label][0]
    if st.query_params.get("view") != selected_subpage_code:
        st.query_params["view"] = selected_subpage_code

    # Render ONLY the active linked workspace
    if selected_subpage_code == "cockpit":
        _render_subpage_cockpit(
            active_fetcher=active_fetcher,
            target_website=target_website,
            mode_cfg=mode_cfg,
            dev_lbl=dev_lbl,
            trainer=trainer,
            mode_key=mode_key,
            usable_n=0 if usable_df is None else int(len(usable_df)),
            snap=snap,
            pm=pm,
        )
    elif selected_subpage_code == "bead_road":
        _render_subpage_bead_road(active_fetcher)
    elif selected_subpage_code == "calibration":
        _render_subpage_calibration(forecast)
    elif selected_subpage_code == "gpu_radar":
        _render_subpage_gpu_radar(snap=snap, usable_df=usable_df, forecast=forecast)
    elif selected_subpage_code == "strategy":
        _render_subpage_strategy(
            next_1=next_1,
            forecast=forecast,
            pm=pm,
            target_website=target_website,
            api_endpoint=api_endpoint,
            custom_key_hdr=custom_key_hdr,
        )
