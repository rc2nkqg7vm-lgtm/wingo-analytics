"""Phase 4 behavioral coverage expansion across ML, DB migrations, DR restore, FastAPI, fetcher, alerts, supervisor & smoke."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import MagicMock, patch

import duckdb
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from core.ingest import make_synthetic_history, normalize_records
from core.validation import validate_records
from database.connection import scoped_connection
from database.repository import save_import_batch, save_records
from database.schema import initialize_schema
from ml.anomaly import UnsupervisedAnomalyWrapper
from ml.hedging_engine import compute_dual_leg_hedge
from ml.live_predictor import LivePredictionEngine
from mlops.champion_challenger import ChampionChallengerManager
from operations.auth import RBACManager
from operations.backup_dr import BackupDRManager
from operations.parameters import ParameterManager


def test_edge_load_smoke_exits_nonzero_on_partial_failure() -> None:
    from scripts.edge_load_smoke import run_smoke

    async def _case() -> int:
        calls = {"n": 0}

        class _FakeResp:
            def __init__(self, code: int, text: str = "{}") -> None:
                self.status_code = code
                self.text = text
                self.headers = {"X-Correlation-ID": "cid-1"}

        class _FakeClient:
            def __init__(self, *args, **kwargs) -> None:
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def get(self, url: str):
                if url.endswith("/api/health"):
                    return _FakeResp(200, '{"ok":true}')
                calls["n"] += 1
                # 1 request succeeds, remaining return 502 -> run_smoke must fail non-zero
                return _FakeResp(200 if calls["n"] == 1 else 502)

        with patch("scripts.edge_load_smoke.httpx.AsyncClient", _FakeClient):
            return await run_smoke("https://example.workers.dev", requests=4, concurrency=2)

    assert asyncio.run(_case()) == 1


def test_anomaly_wrappers_hedging_and_champion_rejection_gates(tmp_path: Path) -> None:
    from sklearn.ensemble import IsolationForest
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import OneClassSVM

    rng = np.random.default_rng(7)
    X = rng.normal(size=(1300, 12)).astype(np.float32)
    y = rng.integers(0, 2, size=1300)

    iso = UnsupervisedAnomalyWrapper(
        family_id="isolation_forest",
        display_name="Isolation Forest",
        detector=IsolationForest(n_estimators=20, random_state=7),
    ).fit(X, y)
    oc = UnsupervisedAnomalyWrapper(
        family_id="one_class_svm",
        display_name="One-Class SVM",
        detector=Pipeline([("s", StandardScaler()), ("svm", OneClassSVM(nu=0.1))]),
    ).fit(X, y)

    p_iso = iso.predict_proba(X[:20])
    p_oc = oc.predict_proba(X[:20])
    assert p_iso.shape == (20, 2) and np.all((p_iso >= 0.05) & (p_iso <= 0.95))
    assert p_oc.shape == (20, 2) and np.all((p_oc >= 0.05) & (p_oc <= 0.95))

    ckpt = iso.save_checkpoint(tmp_path / "iso.pkl")
    assert ckpt.exists()

    # Hedging engine: Pure Violet (4.5x) + low-confidence suppression
    violet_hedge = compute_dual_leg_hedge(
        {
            "predicted_size": "Small",
            "predicted_size_prob": 0.62,
            "predicted_color": "Violet",
            "predicted_color_prob": 0.42,
            "top3_digits": [{"digit": 0, "prob": 0.14}, {"digit": 5, "prob": 0.12}, {"digit": 2, "prob": 0.09}],
        },
        base_stake=100.0,
    )
    assert violet_hedge["color_hedge"]["payout_multiplier"] == 4.5
    assert violet_hedge["color_hedge"]["stake_inr"] > 0.0
    assert violet_hedge["digit_triplet_hedge"]["total_stake_inr"] > 0.0

    # Champion/Challenger negative gates
    mgr = ChampionChallengerManager()
    assert mgr.evaluate_challenger(
        champion_metrics={"brier": 0.24, "ece": 0.03},
        challenger_metrics={"validation_status": "REJECTED", "n": 100, "brier": 0.20, "ece": 0.02},
    )["promote"] is False
    assert mgr.evaluate_challenger(
        champion_metrics={"brier": 0.24, "ece": 0.03},
        challenger_metrics={"validation_status": "PASSED", "n": 10, "brier": 0.20, "ece": 0.02},
        min_eval_n=30,
    )["promote"] is False
    assert mgr.evaluate_challenger(
        champion_metrics={"brier": 0.24, "ece": 0.03},
        challenger_metrics={"validation_status": "PASSED", "n": 100, "brier": 0.20, "ece": 0.25},
    )["promote"] is False
    assert mgr.evaluate_challenger(
        champion_metrics={"brier": 0.24, "ece": 0.03},
        challenger_metrics={"validation_status": "PASSED", "n": 100, "brier": 0.2395, "ece": 0.03},
        min_brier_improvement=0.002,
    )["promote"] is False


def test_live_predictor_checkpoint_save_and_load_parity(tmp_path: Path) -> None:
    raw = make_synthetic_history(120, seed=19, channel_id="synthetic_rng")
    norm, _ = normalize_records(raw)
    clean, _, _ = validate_records(norm)

    eng1 = LivePredictionEngine(gpu_mode="default", prefer_gpu=False)
    eng1.fit_fast_preview(clean)
    saved_paths = eng1.save_checkpoint(path=tmp_path / "ckpts")
    assert Path(saved_paths["bundle_path"]).exists()

    eng2 = LivePredictionEngine(gpu_mode="default", prefer_gpu=False)
    loaded_ok = eng2.load_checkpoint(path=tmp_path / "ckpts")
    assert loaded_ok is True
    p1 = eng1.predict_next_5(clean)
    p2 = eng2.predict_next_5(clean)
    assert p1["next_1"]["period"] == p2["next_1"]["period"]
    assert p1["next_1"]["predicted_size"] == p2["next_1"]["predicted_size"]


def test_legacy_v1_migration_preserves_archived_predictions_and_backup_restore_happy_path(tmp_path: Path) -> None:
    dbp = tmp_path / "legacy_v1.duckdb"
    # Create minimal v1 DB without round_telemetry or import_batches, plus legacy predictions_log
    conn_raw = duckdb.connect(str(dbp))
    conn_raw.execute("CREATE TABLE records (period VARCHAR, number INTEGER, colour VARCHAR)")
    conn_raw.execute("INSERT INTO records VALUES ('202612010001', 7, 'green'), ('202612010002', 2, 'red')")
    conn_raw.execute("CREATE TABLE predictions_log (period VARCHAR, predicted VARCHAR)")
    conn_raw.execute("INSERT INTO predictions_log VALUES ('202612010001', 'Big')")
    conn_raw.close()

    with scoped_connection(dbp, read_only=False) as conn:
        initialize_schema(conn)
        cnt = conn.execute("SELECT COUNT(*) FROM _archived_legacy_predictions_log").fetchone()[0]
        rec_cnt = conn.execute("SELECT COUNT(*) FROM records").fetchone()[0]
    assert cnt == 1
    assert rec_cnt == 2

    # Backup -> corrupt live DB -> restore_backup(..., confirm_restore=True)
    bm = BackupDRManager(db_path=dbp, backup_root=tmp_path / "backups")
    manifest = bm.create_backup(notes="restore_happy_test")
    dbp.write_bytes(b"corrupted-not-duckdb")

    restore_res = bm.restore_backup(manifest["backup_id"], confirm_restore=True)
    assert restore_res["restored"] is True
    assert restore_res["records_count"] == 2
    with scoped_connection(dbp, read_only=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM records").fetchone()[0] == 2


def test_fastapi_additional_routes_error_paths_and_api_key_auth(tmp_path: Path) -> None:
    from api.server import create_app

    dbp = tmp_path / "api_cov.duckdb"
    raw = make_synthetic_history(80, seed=31, channel_id="synthetic_rng")
    norm, _ = normalize_records(raw)
    clean, _, _ = validate_records(norm)
    with scoped_connection(dbp, read_only=False) as conn:
        initialize_schema(conn)
        save_import_batch(conn, "imp_c", "c.csv", len(raw), len(clean), 0, "synthetic", "synthetic_rng")
        save_records(conn, "imp_c", clean, channel_id="synthetic_rng")

    pm = ParameterManager(dbp)
    pm.set_parameter("operations", "auth_required", True, actor="setup", reason="test_full_api")
    rbac = RBACManager(dbp)
    admin = rbac.create_or_update_user("rootadmin", "Admin", password="root-admin-password-1")
    bm = BackupDRManager(db_path=dbp, backup_root=tmp_path / "backups")

    app = create_app(db_path=dbp, param_manager=pm, rbac_manager=rbac, backup_manager=bm, rate_limit_per_min=200)
    client = TestClient(app)

    # Invalid token logs audit event
    assert client.get("/api/v1/feed", headers={"X-API-Key": "wg_invalid_tok_123456"}).status_code == 401
    with scoped_connection(dbp, read_only=True) as conn:
        denials = conn.execute("SELECT status FROM audit_events WHERE status = 'denied_invalid_token'").fetchall()
    assert len(denials) >= 1

    # Valid X-API-Key grants access across remaining endpoints
    hdr = {"X-API-Key": admin["api_token"]}
    for route in (
        "/api/v1/feed",
        "/api/v1/sources",
        "/api/v1/models",
        "/api/v1/gpu/status",
        "/api/v1/training/jobs",
        "/api/v1/evaluation/ledger",
        "/api/v1/experiments",
        "/api/v1/watchdog",
        "/api/v1/notifications",
        "/api/v1/parameters",
        "/api/v1/backups",
        "/api/v1/telegram/status",
    ):
        r = client.get(route, headers=hdr)
        assert r.status_code == 200, f"{route} failed: {r.status_code} {r.text}"

    assert client.post("/api/v1/training/jobs/nonexistent/pause", headers=hdr).status_code == 404
    assert client.post("/api/v1/training/jobs/nonexistent/bogus", headers=hdr).status_code == 400
    assert client.post("/api/v1/backups/missing_bkp_id/verify", headers=hdr).status_code == 404

    # /health/ready degrades to 503 when DB file cannot be opened cleanly
    bad_db = tmp_path / "broken_ready.duckdb"
    bad_db.write_bytes(b"corrupted")
    app_bad = create_app(db_path=bad_db, param_manager=ParameterManager(tmp_path / "pm2.duckdb"), rbac_manager=rbac)
    r_ready = TestClient(app_bad).get("/health/ready")
    assert r_ready.status_code == 503


def test_alert_dispatcher_httpx_mock_fetcher_5xx_circuit_and_supervisor_mock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from operations.supervisor import WinGoSupervisor
    from services import alert_dispatcher
    from services.fetcher import WinGoDataFetcher

    # 1. AlertDispatcher.dispatch executes real httpx formatting & response checking
    monkeypatch.setattr(alert_dispatcher, "CONFIG_PATH", tmp_path / "disp_cfg.json")
    sent_requests: list[tuple[str, dict]] = []

    class _FakeHttpxClient:
        is_closed = False

        def post(self, url: str, json: dict | None = None, **kwargs):
            sent_requests.append((url, dict(json or {})))
            req = httpx.Request("POST", url)
            return httpx.Response(200, json={"ok": True}, request=req)

    monkeypatch.setattr(alert_dispatcher, "_get_http_client", lambda: _FakeHttpxClient())
    disp = alert_dispatcher.AlertDispatcher(bot_token="123456:TOKEN", chat_id="999")
    ok = disp.dispatch(
        alert_dispatcher.SniperAlertPayload(
            period_id="20261210100050101",
            direction="BIG",
            consensus_ratio="20 / 24",
            conformal_guarantee="90% PAC",
            confidence="65.0%",
            entropy_score="0.31",
            recommended_stake="2u",
        )
    )
    assert ok is True
    assert sent_requests and "sendMessage" in sent_requests[0][0]

    # 2. WinGoDataFetcher opens circuit breaker when sync fails repeatedly, and preserves datetime _last_fetch_time on success
    ft = WinGoDataFetcher(mode="yaarwin", db_path=tmp_path / "ft.duckdb", queue_path=tmp_path / "q.sqlite", sync_clock=False)
    sample_raw = make_synthetic_history(5, seed=99, channel_id="wingo_30s")
    with patch.object(ft, "_fetch_yaarwin_data", return_value=sample_raw):
        ok_res = ft.sync_latest_yaarwin(force=True)
    assert ok_res["success"] is True
    st = ft.get_status()
    assert isinstance(st["last_fetch_time"], str) and "T" in st["last_fetch_time"]

    with patch.object(ft, "_fetch_yaarwin_data", side_effect=RuntimeError("HTTP 503 origin down")):
        fail_res = ft.sync_latest_yaarwin(force=True)
    assert fail_res["success"] is False
    assert fail_res["circuit_open"] is True

    # 3. WinGoSupervisor start_all/stop_all with mocked Popen
    from operations.process_control import clear_stop_sentinel

    sup = WinGoSupervisor(include_ui=False, include_poller=False, include_api=True)
    fake_proc = MagicMock()
    fake_proc.pid = 424242
    fake_proc.poll.return_value = None
    try:
        with (
            patch("operations.supervisor.free_ports"),
            patch("operations.supervisor.subprocess.Popen", return_value=fake_proc),
            patch("operations.supervisor.terminate_pid", return_value=True),
            patch("operations.supervisor.is_pid_alive", return_value=True),
            patch("operations.supervisor.HEARTBEAT_FILE", tmp_path / "heartbeat.json"),
            patch("operations.supervisor.SUPERVISOR_STATUS_FILE", tmp_path / "sup_status.json"),
            patch("operations.supervisor.SUPERVISOR_PID_FILE", tmp_path / "sup.pid"),
        ):
            sup.start_all()
            assert sup.get_status()["services"]["api"]["status"] == "RUNNING"
            sup.stop_all()
            assert sup.get_status()["services"]["api"]["status"] == "STOPPED"
    finally:
        clear_stop_sentinel()
