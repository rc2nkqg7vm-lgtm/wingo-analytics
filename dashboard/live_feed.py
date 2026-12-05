"""Apple Cupertino Tahoe Live Feed, Source Failover & IST Ingestion Control Center.

Features:
- High-fidelity Cupertino status cards with real-time pulsing connection beacons
- Millisecond IST clock synchronization & network drift telemetry
- Multi-Source Failover Matrix (YaarWin Official API, WebSocket stream, Local DuckDB Replay)
- In-memory 120-draw RingBuffer monitor and persistent queue management
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from dashboard.theme import metric_card, render_html
from database.connection import get_db_path
from services.fetcher import WinGoDataFetcher, get_fetcher
from time_service.clock import format_ist_timestamp, get_time_service


def _render_live_snapshot_body(active_fetcher: WinGoDataFetcher) -> None:
    """Render Cupertino live status header, health telemetry, failover matrix, and deduplicated rounds."""
    status = active_fetcher.get_status()
    time_snap = status.get("time_calibration") or get_time_service().get_snapshot().to_dict()
    queue_metrics = status.get("queue") or {}
    sources_raw = status.get("sources") or {}
    sources_rows = sources_raw.get("sources", []) if isinstance(sources_raw, dict) else list(sources_raw)
    ws_info = status.get("websocket") or {}

    recent = active_fetcher.get_live_recent_rounds(25)
    latest_period = (
        str(recent[-1].get("period"))
        if recent and recent[-1].get("period")
        else (status.get("last_period") or "Syncing...")
    )
    ext_poller = active_fetcher.get_external_poller_activity() if not status.get("is_running") else None

    running = bool(status.get("is_running"))
    paused = bool(status.get("is_paused"))

    if paused:
        badge_color, badge_text, beacon_color = "#FF9F0A", "PAUSED", "#FF9F0A"
    elif running:
        badge_color, badge_text, beacon_color = "#34C759", "RUNNING (ACTIVE STREAM)", "#34C759"
    elif ext_poller is not None:
        badge_color, badge_text, beacon_color = "#34C759", f"EXTERNAL POLLER ({ext_poller['age_seconds']:.0f}s ago)", "#34C759"
    else:
        badge_color, badge_text, beacon_color = "#64748B", "STANDBY (READY TO CONNECT)", "#64748B"

    # 1. Cupertino Feed Status Hero
    render_html(
        f"""
        <div style="background: linear-gradient(135deg, rgba(255, 255, 255, 0.95) 0%, rgba(245, 248, 255, 0.92) 100%);
                    backdrop-filter: blur(32px) saturate(180%); border: 1.5px solid rgba(0, 113, 227, 0.20);
                    border-radius: 20px; padding: 20px 24px; margin-bottom: 20px;
                    box-shadow: 0 8px 30px rgba(15, 23, 42, 0.06);">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 14px;">
                <div>
                    <div style="display: inline-flex; align-items: center; gap: 6px; background: rgba(0, 113, 227, 0.10);
                                color: #0071E3; padding: 3px 12px; border-radius: 999px; font-size: 0.72rem; font-weight: 800;
                                letter-spacing: 0.05em; text-transform: uppercase; margin-bottom: 6px;">
                        <span style="width: 8px; height: 8px; border-radius: 50%; background: {beacon_color}; display: inline-block;
                                     box-shadow: 0 0 8px {beacon_color};"></span>
                        Official YaarWin WinGo 30s Ingestion Pipeline
                    </div>
                    <h2 style="margin: 0; font-size: 1.50rem; font-weight: 800; color: #0F172A; letter-spacing: -0.02em;">
                        📡 Live Feed, Multi-Source Failover & Time Sync
                    </h2>
                    <p style="margin: 4px 0 0; font-size: 0.82rem; color: #64748B;">
                        Zero-buffering in-memory ringbuffer, high-throughput DuckDB ingestion, and millisecond IST synchronization.
                    </p>
                </div>
                <div style="text-align: right; background: rgba(255, 255, 255, 0.85); border: 1px solid rgba(15, 23, 42, 0.08);
                            border-radius: 14px; padding: 10px 18px;">
                    <div style="font-size: 0.65rem; font-weight: 700; color: #64748B; text-transform: uppercase;">Latest Verified Period</div>
                    <div style="font-size: 1.30rem; font-weight: 800; color: #0F172A; font-variant-numeric: tabular-nums;">
                        {html.escape(str(latest_period))}
                    </div>
                    <div style="font-size: 0.68rem; font-weight: 700; color: {badge_color};">
                        ● {badge_text}
                    </div>
                </div>
            </div>
        </div>
        """
    )

    # 2. Telemetry Strip
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        metric_card(
            "DuckDB Database Rows",
            f"{int(status.get('db_watermark_count', 0)):,}",
            delta="Persistent Storage Ready",
        )
    with m2:
        metric_card(
            "Session Draws Ingested",
            f"{int(status.get('rounds_fetched_count', 0)):,}",
            delta="In-Memory RingBuffer",
        )
    with m3:
        metric_card(
            "Queue Depth",
            f"{int(queue_metrics.get('depth', 0)):,}",
            delta=f"Dead-letter: {int(queue_metrics.get('dead_letter_depth', 0))}",
        )
    with m4:
        metric_card(
            "WebSocket Client",
            "CONNECTED" if ws_info.get("connected") else ("FALLBACK" if ws_info.get("ws_url") else "REST POLLING"),
            delta=f"Failures: {int(status.get('consecutive_failures', 0))}",
        )
    with m5:
        metric_card(
            "IST Calibration Drift",
            f"{float(time_snap.get('drift_ppm', 0.0)):+.2f} ppm",
            delta=f"RTT: {float(time_snap.get('rtt_ms', 0.0)):.1f} ms (±{float(time_snap.get('uncertainty_ms', 0.0)):.1f}ms)",
        )

    if status.get("last_error"):
        st.warning(f"Ingestion notice: {status['last_error']}")

    st.markdown("---")

    # 3. Failover Matrix & Recent Buffer Split
    c_left, c_right = st.columns([1.2, 1.0])
    with c_left:
        st.markdown("#### 🛡️ Multi-Source Failover Health Matrix")
        st.caption("Active data sources monitored for latency, error rates, and automatic failover.")
        if sources_rows:
            st.dataframe(pd.DataFrame(sources_rows), width="stretch", hide_index=True)
        else:
            st.info("Operating with primary YaarWin REST/SSE ingestion channel.")

        if int(queue_metrics.get("depth", 0)) > 0:
            if st.button("Drain Persistent Queue to DuckDB", key="lf_drain_q_btn"):
                drain_res = active_fetcher.drain_persistent_queue(max_items=200)
                st.success(
                    f"Drained queue: persisted={drain_res['persisted']}, "
                    f"requeued={drain_res['requeued']}, dead_lettered={drain_res['dead_lettered']}"
                )

    with c_right:
        st.markdown("#### ⚡ Live In-Memory RingBuffer Rounds (IST +05:30)")
        st.caption("Most recent 25 rounds stored in fast zero-latency memory buffer.")
        if recent:
            rec_df = pd.DataFrame(recent)
            if "timestamp" in rec_df.columns:
                rec_df["timestamp_ist"] = rec_df["timestamp"].map(format_ist_timestamp)
            cols_show = [
                c
                for c in ["period", "number", "big_small", "colors", "timestamp_ist", "source_used"]
                if c in rec_df.columns
            ]
            st.dataframe(
                rec_df[cols_show].iloc[::-1].rename(
                    columns={
                        "period": "Period",
                        "number": "Num",
                        "big_small": "Size",
                        "colors": "Color",
                        "timestamp_ist": "Draw Time (IST)",
                        "source_used": "Source",
                    }
                ),
                width="stretch",
                hide_index=True,
            )
        else:
            if st.button("Warm Buffer From DuckDB", key="lf_warm_btn"):
                loaded = active_fetcher.warm_buffer_from_db(limit=50)
                st.info(f"Loaded {loaded} historical row(s) into live ring buffer.")
            else:
                st.info("Live ring buffer empty. Click 'Sync Now' or 'Warm Buffer From DuckDB'.")


if hasattr(st, "fragment"):

    @st.fragment(run_every=5)
    def _render_live_snapshot_autorefresh(active_fetcher: WinGoDataFetcher) -> None:
        _render_live_snapshot_body(active_fetcher)

else:

    def _render_live_snapshot_autorefresh(active_fetcher: WinGoDataFetcher) -> None:
        _render_live_snapshot_body(active_fetcher)


def render_live_feed_panel(
    *,
    db_path: Optional[str | Path] = None,
    fetcher: Optional[WinGoDataFetcher] = None,
) -> None:
    """Render live YaarWin/HTTP/WS ingestion controls, source failover health, queue & IST clock state."""
    target_db = Path(db_path) if db_path is not None else get_db_path()
    active_fetcher = fetcher or get_fetcher(db_path=target_db)
    status = active_fetcher.get_status()
    running = bool(status.get("is_running"))
    paused = bool(status.get("is_paused"))

    c_ctl, c_ref = st.columns([5.0, 1.2])
    with c_ref:
        auto_refresh = st.checkbox("Auto-refresh (5s)", value=True, key="lf_auto_refresh")

    with c_ctl:
        b1, b2, b3, b4, b5, b6 = st.columns(6)
        with b1:
            if st.button("▶ Start Poller", key="lf_start_btn", disabled=running, width="stretch"):
                active_fetcher.start()
                st.toast("Ingestion poller started.")
        with b2:
            if st.button("⏸ Pause", key="lf_pause_btn", disabled=(not running or paused), width="stretch"):
                active_fetcher.pause()
                st.toast("Ingestion paused.")
        with b3:
            if st.button("⏯ Resume", key="lf_resume_btn", disabled=(not paused), width="stretch"):
                active_fetcher.resume()
                st.toast("Ingestion resumed.")
        with b4:
            if st.button("⏹ Stop", key="lf_stop_btn", disabled=(not running), width="stretch"):
                active_fetcher.stop()
                st.toast("Ingestion stopped cleanly.")
        with b5:
            if st.button("🔄 Sync Now", key="lf_sync_btn", width="stretch"):
                res = active_fetcher.tick_once()
                if res.get("success"):
                    st.success(f"Synced via {res.get('source_used')}: +{res.get('records_added', 0)} new record(s).")
                else:
                    st.warning(f"Sync notice: {res.get('error', 'No records persisted')}")
        with b6:
            if st.button("🔌 Reconnect", key="lf_reconnect_btn", width="stretch"):
                active_fetcher.reconnect()
                st.info("Circuit breakers reset and reconnection attempted.")

    if auto_refresh:
        _render_live_snapshot_autorefresh(active_fetcher)
    else:
        _render_live_snapshot_body(active_fetcher)
