"""Regression tests for critical bugs fixed during whole-project code review."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import hashlib
import json
import threading
import uuid

import numpy as np
import pandas as pd
import pytest

from analytics.changepoint import bayesian_online_changepoint_detection
from analytics.gpu_models import TensorMarkov5D
from analytics.regime_hmm import WinGoRegimeHMM
from compute.shm_ring_buffer import SharedMemoryRingBuffer
from ml.live_predictor import compute_sniper_optimization
from ml.sniper_gate import SniperParetoGate
from operations.backup_dr import BackupDRManager
from operations.process_control import wait_and_activate_services
import services.alert_dispatcher as ad


def test_alert_dispatcher_add_extra_chat_no_deadlock(tmp_path, monkeypatch) -> None:
    cfg = tmp_path / "notifications_config.json"
    monkeypatch.setattr(ad, "CONFIG_PATH", cfg)
    disp = ad.AlertDispatcher(
        bot_token="",
        chat_id="10001",
        webhook_url=None,
    )
    assert disp.add_extra_chat("20002") is True
    disp._load_config()
    assert "20002" in disp.extra_chats
    assert "20002" in ad.AlertDispatcher(bot_token="", chat_id="10001", webhook_url=None).extra_chats
    assert disp.remove_extra_chat("20002") is True
    disp._load_config()
    assert "20002" not in disp.extra_chats
    disp.set_last_dispatched_period("20261205100050001")
    assert disp.get_last_dispatched_period() == "20261205100050001"


def test_regime_hmm_fit_remains_row_stochastic() -> None:
    hmm = WinGoRegimeHMM()
    for seq in (
        [8, 9, 7, 6, 8, 9, 7, 8, 9, 6, 7, 8] * 4,
        [8, 2, 7, 1, 9, 0, 6, 3, 8, 2, 7, 4] * 4,
        [0, 1, 5, 6, 2, 7, 3, 8, 4, 9] * 5,
    ):
        hmm.fit(seq)
        assert hmm.trans_mat.shape == (3, 3)
        assert np.all(hmm.trans_mat >= 0.0)
        assert np.allclose(hmm.trans_mat.sum(axis=1), 1.0, atol=1e-6)


def test_bocpd_map_run_lengths_accurate_under_pruning() -> None:
    n = 120
    df = pd.DataFrame(
        {
            "period": [f"2026120510005{i + 1:04d}" for i in range(n)],
            "number": [8] * n,
            "big_small": ["Big"] * n,
        }
    )
    res = bayesian_online_changepoint_detection(df, hazard_rate=0.05, metric="big_small")
    assert res is not None
    assert len(res["map_run_lengths"]) == n
    assert max(res["map_run_lengths"]) >= 90


def test_sniper_optimization_agreement_and_standby_circuit_breaker() -> None:
    votes = [{"family_id": f"m{i}", "call_size": "Big" if i < 20 else "Small"} for i in range(24)]
    opt = compute_sniper_optimization(
        {"predicted_size": "Big", "predicted_size_prob": 0.72, "prob_red": 0.6, "prob_green": 0.3, "top3_digits": []},
        votes,
        {"size_streak": {"length": 3, "side": "Big"}},
        {"ensemble_holdout_bs_accuracy": 0.65},
    )
    assert opt["model_agreement_count"] == 20
    assert opt["total_models_voting"] == 24

    audits = [
        {"period": "20261205100050010", "size_hit": True, "unit_pnl": 0.96, "is_sniper_call": True},
        {"period": "20261205100050009", "size_hit": False, "unit_pnl": 0.0, "is_sniper_call": False, "is_standby": True},
        {"period": "20261205100050008", "size_hit": False, "unit_pnl": 0.0, "is_sniper_call": False, "is_standby": True},
        {"period": "20261205100050007", "size_hit": False, "unit_pnl": 0.0, "is_sniper_call": False, "is_standby": True},
        {"period": "20261205100050006", "size_hit": False, "unit_pnl": -1.0, "is_sniper_call": True},
        {"period": "20261205100050005", "size_hit": False, "unit_pnl": -1.0, "is_sniper_call": True},
        {"period": "20261205100050004", "size_hit": False, "unit_pnl": -1.0, "is_sniper_call": True},
        {"period": "20261205100050003", "size_hit": False, "unit_pnl": -1.0, "is_sniper_call": True},
    ]
    tripped, _ = SniperParetoGate.evaluate_circuit_breaker(audits)
    assert tripped is False


def test_backup_dr_path_traversal_blocked(tmp_path) -> None:
    db_file = tmp_path / "db" / "wingo.duckdb"
    db_file.parent.mkdir(parents=True, exist_ok=True)
    db_file.write_bytes(b"dummy")
    broot = tmp_path / "backups"
    broot.mkdir(parents=True, exist_ok=True)

    mgr = BackupDRManager(db_path=db_file, backup_root=broot)
    outside = tmp_path / "outside_snap"
    outside.mkdir()
    (outside / "manifest.json").write_text("{}", encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        mgr.verify_restore_integrity(outside)

    snap = broot / "snap1"
    snap.mkdir()
    escaped_file = tmp_path / "secret.txt"
    escaped_file.write_text("sensitive", encoding="utf-8")
    files = [{"relpath": "../../secret.txt", "sha256": "0" * 64}]
    canon = json.dumps({"backup_id": "snap1", "records_count": 0, "files": files}, sort_keys=True)
    (snap / "manifest.json").write_text(
        json.dumps(
            {
                "backup_id": "snap1",
                "records_count": 0,
                "files": files,
                "sha256_manifest": hashlib.sha256(canon.encode("utf-8")).hexdigest(),
                "source_db_path": str(db_file),
            }
        ),
        encoding="utf-8",
    )
    res = mgr.verify_restore_integrity("snap1")
    assert res["verified"] is False
    assert any("invalid_relpath" in m for m in res["mismatches"])


def test_loopback_proxy_bypass_under_proxy_env(monkeypatch) -> None:
    class _OkHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')

        def do_POST(self) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"started"}')

        def log_message(self, fmt: str, *args) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _OkHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
        res = wait_and_activate_services(
            api_url=f"http://127.0.0.1:{port}",
            ui_url=f"http://127.0.0.1:{port}",
            timeout_s=3.0,
        )
        assert res["api_ready"] is True
        assert res["ui_ready"] is True
    finally:
        server.shutdown()
        server.server_close()


def test_shm_ring_buffer_preserves_trailing_nulls_and_tm5d_priors() -> None:
    shm_name = f"wingo_reg_{uuid.uuid4().hex[:10]}"
    writer = SharedMemoryRingBuffer(shm_name, capacity=4, item_size=32, create=True)
    reader = SharedMemoryRingBuffer(shm_name, create=False)
    try:
        payload = b"tick\x00\x00\x01\x00"
        assert writer.push(payload) is True
        drained = reader.pop_all()
        assert drained == [payload]
    finally:
        reader.close()
        writer.close()
        writer.unlink()

    tm = TensorMarkov5D(prefer_gpu=False)
    assert tm.predict_horizon(5, steps=0) == []
    unfitted = tm.predict_horizon(5, steps=1)
    assert unfitted[0]["prob_red"] == pytest.approx(0.40)
    assert unfitted[0]["prob_green"] == pytest.approx(0.40)
    assert unfitted[0]["prob_violet"] == pytest.approx(0.20)
