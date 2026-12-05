"""Operations Control Center: Watchdog Health, Notifications, Backups/DR & RBAC Security."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from dashboard.theme import metric_card
from database.connection import get_db_path
from operations.auth import RBACManager
from operations.backup_dr import BackupDRManager
from operations.notifications import NotificationManager
from operations.process_control import get_system_processes_status, stop_all_processes
from operations.watchdog import WatchdogManager
from services.system_monitor import get_system_snapshot


def render_operations_panel(*, db_path: Optional[str | Path] = None) -> None:
    """Render system telemetry, watchdog circuit state, alerts, DR backups & RBAC user administration."""
    target_db = Path(db_path) if db_path is not None else get_db_path()
    sys_snap = get_system_snapshot()
    res = sys_snap.get("resources") or {}
    notifier = NotificationManager(target_db)
    bm = BackupDRManager(target_db)
    rbac = RBACManager(target_db)
    wd = WatchdogManager(notifier=notifier)
    wd.register_component("database", stall_timeout_seconds=120.0)
    wd.register_component("streamlit_ui", stall_timeout_seconds=120.0)
    wd_eval = wd.evaluate_health(attempt_heal=False)

    o1, o2, o3, o4 = st.columns(4)
    with o1:
        metric_card("Operational Mode", wd_eval["operational_mode"], delta=wd_eval["mode_reason"])
    with o2:
        metric_card("CPU / Host RAM", f"{res.get('cpu_percent', 0.0):.1f}%", delta=f"{res.get('ram_percent', 0.0):.1f}% used")
    with o3:
        metric_card("Process RSS", f"{res.get('process_rss_mb', 0.0):.1f} MB", delta=f"Uptime: {sys_snap.get('uptime_seconds', 0):.0f}s")
    with o4:
        metric_card("Recent Errors", str(sys_snap.get("error_count", 0)), delta=f"Inferences: {sys_snap.get('inference_count', 0)}")

    st.divider()
    op_t1, op_t2, op_t3, op_t4 = st.tabs(
        ["🔔 Alerts & Notifications", "💾 Checksummed DR Backups", "🔐 RBAC Security", "🛑 Processes & Kill Switch"]
    )

    with op_t1:
        c_btn1, c_btn2 = st.columns([1.0, 2.0])
        with c_btn1:
            if st.button("Send Diagnostic Test Alert", key="ops_test_alert_btn"):
                notifier.emit_alert(
                    severity="info",
                    category="diagnostic",
                    title="Manual Operations Diagnostic Alert",
                    message="Verified in-app notification pipeline from Operations Control Center.",
                )
                st.toast("Diagnostic alert logged.")
        alerts_df = notifier.list_alerts(unacknowledged_only=False, limit=50)
        if not alerts_df.empty:
            st.dataframe(alerts_df, width="stretch", hide_index=True)
            unack = alerts_df[alerts_df["acknowledged"] == False]  # noqa: E712
            if not unack.empty:
                sel_aid = st.selectbox("Acknowledge Alert ID", unack["alert_id"].tolist(), key="ops_ack_select")
                if st.button("Acknowledge Selected Alert", key="ops_ack_btn"):
                    notifier.acknowledge_alert(sel_aid, actor="streamlit_operator")
                    st.success(f"Acknowledged alert {sel_aid}")
        else:
            st.info("No alerts recorded in alert_history.")

    with op_t2:
        if st.button("📦 Create Checksummed Snapshot Backup", key="ops_create_backup_btn"):
            if target_db.exists():
                manifest = bm.create_backup(notes="streamlit_manual_dr_backup")
                st.success(f"Created verified snapshot `{manifest['backup_id']}` (SHA-256 `{manifest['sha256_manifest'][:16]}...`).")
            else:
                st.warning("DuckDB file does not exist yet to back up.")

        bkps = bm.list_backups(limit=30)
        if bkps:
            st.dataframe(pd.DataFrame(bkps), width="stretch", hide_index=True)
            bkp_ids = [b["backup_id"] for b in bkps if "backup_id" in b]
            if bkp_ids:
                ver_id = st.selectbox("Select Backup ID for Isolated Restore Drill", bkp_ids, key="ops_verify_bkp_select")
                if st.button("Verify Isolated Restore Integrity", key="ops_verify_bkp_btn"):
                    drill = bm.verify_restore_integrity(ver_id)
                    if drill.get("verified"):
                        st.success(
                            f"Restore Drill PASSED: {drill['files_verified']} files SHA-verified, "
                            f"{drill['restored_records_count']} rows intact."
                        )
                    else:
                        st.error(f"Restore Drill FAILED: {drill}")
        else:
            st.info("No DR snapshot backups created yet.")

    with op_t3:
        st.markdown("#### Provision / Update Local RBAC User & API Token")
        with st.form("rbac_user_form"):
            uname = st.text_input("Username", value="", placeholder="operator_1")
            urole = st.selectbox("Role", ["Viewer", "Operator", "Admin"], index=1)
            upw = st.text_input("Password", type="password", placeholder="Min 8 chars recommended")
            sub = st.form_submit_button("Create / Update User")
            if sub:
                if not uname.strip():
                    st.error("Username cannot be empty.")
                else:
                    created = rbac.create_or_update_user(uname.strip(), urole, password=upw or None)
                    st.success(f"Saved user `{created['username']}` ({created['role']}). Copy API token once:")
                    st.code(created["api_token"], language="text")

    with op_t4:
        st.markdown("#### Managed Service Processes & Emergency Kill Switch")
        proc_snap = get_system_processes_status()
        procs = proc_snap.get("processes") or {}
        if procs:
            st.dataframe(pd.DataFrame(list(procs.values())), width="stretch", hide_index=True)
        else:
            st.info("No background services currently registered in platform_pids.json.")
        c_p1, c_p2 = st.columns(2)
        with c_p1:
            if st.button("⏹ Stop All Background Workers", key="ops_stop_all_btn", width="stretch"):
                st.session_state["_user_stopped_trainer"] = True
                res_s = stop_all_processes(terminate_self=False, kill_external_services=True, kill_web_servers=False, reason="ops_panel_stop_all")
                st.warning(f"Stopped workers at {res_s['timestamp_ist']}: {len(res_s['terminated_pids'])} external PID(s) terminated.")
        with c_p2:
            if st.button("☢ Trigger Full Kill Switch", key="ops_kill_all_btn", type="primary", width="stretch"):
                stop_all_processes(terminate_self=True, kill_external_services=True, kill_web_servers=True, reason="ops_panel_kill_switch")
                st.error("Kill switch dispatched to all WinGo services.")
