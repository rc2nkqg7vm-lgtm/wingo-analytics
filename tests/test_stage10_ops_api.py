"""Stage 10 tests: Operations (Parameters, RBAC, Watchdog, Notifications, Backup/DR) & FastAPI."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from core.ingest import make_synthetic_history, normalize_records
from core.validation import validate_records
from database.connection import scoped_connection
from database.repository import save_import_batch, save_records
from database.schema import initialize_schema
from operations.auth import RBACManager
from operations.backup_dr import BackupDRManager
from operations.notifications import NotificationManager
from operations.parameters import ParameterManager
from operations.watchdog import WatchdogManager
from services.fetcher import WinGoDataFetcher


def _seed_db(db_path: Path, n: int = 120) -> None:
    raw = make_synthetic_history(n=n, seed=77, channel_id="synthetic_rng")
    norm, _ = normalize_records(raw)
    clean, _, _ = validate_records(norm)
    with scoped_connection(db_path, read_only=False) as conn:
        initialize_schema(conn)
        save_import_batch(
            conn,
            import_id="imp_stage10",
            filename="synthetic_seed",
            rows_total=len(raw),
            rows_valid=len(clean),
            rows_excluded=0,
            source_type="synthetic",
            channel_id="synthetic_rng",
        )
        save_records(conn, clean_df=clean, import_id="imp_stage10")


class TestOperationsManagers:
    def test_parameter_validation_and_audit_history(self, tmp_path: Path) -> None:
        dbp = tmp_path / "ops_param.duckdb"
        pm = ParameterManager(dbp)
        assert pm.get("ingestion", "poll_interval_s") == 30.0
        with pytest.raises(ValueError):
            pm.set_parameter("ingestion", "poll_interval_s", 0.01)  # below min_val=1.0
        with pytest.raises(KeyError):
            pm.get("nonexistent", "key")

        res = pm.set_parameter("mlops", "calibration_method", "isotonic", actor="admin", reason="unit_test")
        assert res["new_value"] == "isotonic" and res["requires_retrain"] is True
        hist = pm.get_history()
        assert len(hist) == 1 and hist.iloc[0]["param_key"] == "calibration_method"

        # Reload persistence across instances
        pm2 = ParameterManager(dbp)
        assert pm2.get("mlops", "calibration_method") == "isotonic"

    def test_notifications_dedup_escalation_and_ack(self, tmp_path: Path) -> None:
        dbp = tmp_path / "ops_notif.duckdb"
        nm = NotificationManager(dbp, cooldown_seconds=1.0)
        a1 = nm.emit_alert(severity="warning", category="drift", title="Drift high", message="PSI=0.31", dedup_key="drift_k")
        assert a1["suppressed"] is False and a1["escalation_level"] == 1
        a2 = nm.emit_alert(severity="warning", category="drift", title="Drift high", message="PSI=0.32", dedup_key="drift_k")
        assert a2["suppressed"] is True  # suppressed within cooldown

        assert nm.acknowledge_alert(a1["alert_id"], actor="op1") is True
        unack = nm.list_alerts(unacknowledged_only=True)
        assert unack.empty
        assert len(nm.list_alerts(unacknowledged_only=False)) == 1

    def test_watchdog_circuit_breaker_and_self_heal(self, tmp_path: Path) -> None:
        dbp = tmp_path / "ops_wd.duckdb"
        nm = NotificationManager(dbp, cooldown_seconds=1.0)
        wd = WatchdogManager(notifier=nm)
        healed_called = {"count": 0}

        def _heal() -> bool:
            healed_called["count"] += 1
            return True

        wd.register_component("poller", stall_timeout_seconds=1.0, max_failures=2, cooldown_seconds=1.0, heal_callback=_heal)
        assert wd.can_execute("poller") is True
        assert wd.record_failure("poller", "timeout") == "CLOSED"
        assert wd.record_failure("poller", "timeout 2") == "OPEN"
        assert wd.can_execute("poller") is False

        h = wd.evaluate_health(attempt_heal=True)
        assert healed_called["count"] == 1
        assert h["components"]["poller"]["state"] == "CLOSED"
        assert wd.evaluate_health(attempt_heal=False)["operational_mode"] == "NORMAL"

        with pytest.raises(ValueError):
            wd.set_mode("INVALID_MODE")
        assert wd.set_mode("READ_ONLY", reason="maintenance") == "READ_ONLY"

    def test_backup_creation_checksum_and_restore_drill(self, tmp_path: Path) -> None:
        dbp = tmp_path / "ops_dr.duckdb"
        _seed_db(dbp, n=120)
        bm = BackupDRManager(db_path=dbp, backup_root=tmp_path / "backups")

        manifest = bm.create_backup(notes="stage10_test")
        assert manifest["records_count"] == 120
        assert Path(bm.backup_root / manifest["backup_id"] / "manifest.json").exists()

        verify = bm.verify_restore_integrity(manifest["backup_id"])
        assert verify["verified"] is True
        assert verify["restored_records_count"] == 120
        assert "records" in verify["tables_found"]

        with pytest.raises(PermissionError):
            bm.restore_backup(manifest["backup_id"], confirm_restore=False)

        # Corrupt a checksum and verify tampered detection works
        mpath = bm.backup_root / manifest["backup_id"] / "manifest.json"
        tampered = json.loads(mpath.read_text(encoding="utf-8"))
        tampered["files"][0]["sha256"] = "0" * 64
        mpath.write_text(json.dumps(tampered), encoding="utf-8")
        bad_verify = bm.verify_restore_integrity(manifest["backup_id"])
        assert bad_verify["verified"] is False
        assert bad_verify["mismatches"]


class TestFastAPIServiceAndRBAC:
    def test_api_endpoints_auth_rbac_and_zero_gambling_endpoints(self, tmp_path: Path) -> None:
        from api.server import create_app

        dbp = tmp_path / "api_test.duckdb"
        _seed_db(dbp, n=120)

        pm = ParameterManager(dbp)
        rbac = RBACManager(dbp)
        admin = rbac.create_or_update_user("alice", "Admin", password="secret-admin-password")
        viewer = rbac.create_or_update_user("bob", "Viewer", password="secret-viewer-password")
        pm.set_parameter("operations", "auth_required", True, actor="setup", reason="enable_rbac_test")

        fetcher = WinGoDataFetcher(interval=1.0, mode="simulation", db_path=dbp, queue_path=tmp_path / "q.sqlite", sync_clock=False)
        bm = BackupDRManager(db_path=dbp, backup_root=tmp_path / "backups")
        app = create_app(db_path=dbp, fetcher=fetcher, param_manager=pm, rbac_manager=rbac, backup_manager=bm, rate_limit_per_min=100)
        client = TestClient(app)

        # Health & Prometheus metrics always readable
        r_live = client.get("/health/live")
        assert r_live.status_code == 200 and r_live.json()["status"] == "alive"
        r_ready = client.get("/health/ready")
        assert r_ready.status_code == 200 and r_ready.json()["records_count"] == 120
        r_met = client.get("/metrics")
        assert r_met.status_code == 200 and "wingo_uptime_seconds" in r_met.text
        assert "X-Correlation-ID" in r_live.headers
        assert r_live.headers["X-Frame-Options"] == "DENY"

        # Verify RBAC enforcement
        assert client.get("/api/v1/records").status_code == 401
        v_hdr = {"Authorization": f"Bearer {viewer['api_token']}"}
        a_hdr = {"Authorization": f"Bearer {admin['api_token']}"}

        # Viewer can read records, stats, models, gpu status
        rec = client.get("/api/v1/records?window=all&limit=25", headers=v_hdr)
        assert rec.status_code == 200 and rec.json()["count"] == 120
        st = client.get("/api/v1/analysis/statistical?window=all", headers=v_hdr)
        assert st.status_code == 200 and st.json()["status"] == "completed"
        fam = client.get("/api/v1/models/families", headers=v_hdr)
        assert fam.status_code == 200 and fam.json()["count"] >= 22

        # Viewer denied Admin/Operator routes
        r_forbid = client.post(
            "/api/v1/parameters",
            json={"group": "ingestion", "key": "poll_interval_s", "value": 15.0},
            headers=v_hdr,
        )
        assert r_forbid.status_code == 403
        assert client.post("/api/v1/ingestion/sync-now", headers=v_hdr).status_code == 403

        # Admin / Operator allowed
        assert client.post("/api/v1/ingestion/sync-now", headers=a_hdr).status_code == 200
        upd = client.post(
            "/api/v1/parameters",
            json={"group": "ingestion", "key": "poll_interval_s", "value": 15.0, "reason": "api_test"},
            headers=a_hdr,
        )
        assert upd.status_code == 200 and upd.json()["new_value"] == 15.0

        bkp = client.post("/api/v1/backups/create", json={"notes": "api_backup"}, headers=a_hdr)
        assert bkp.status_code == 200
        bid = bkp.json()["backup_id"]
        ver = client.post(f"/api/v1/backups/{bid}/verify", headers=a_hdr)
        assert ver.status_code == 200 and ver.json()["verified"] is True

        # Confirm zero actionable gambling/betting endpoints exist
        paths = {route.path for route in app.routes}
        assert not any(bad in p.lower() for p in paths for bad in ("predict", "betting", "signal", "stake"))

    def test_api_rate_limiter_enforced(self, tmp_path: Path) -> None:
        from api.server import create_app

        dbp = tmp_path / "rate_test.duckdb"
        pm = ParameterManager(dbp)
        app = create_app(db_path=dbp, param_manager=pm, rate_limit_per_min=3)
        client = TestClient(app)
        assert client.get("/api/v1/time").status_code == 200
        assert client.get("/api/v1/time").status_code == 200
        assert client.get("/api/v1/time").status_code == 200
        assert client.get("/api/v1/time").status_code == 429
