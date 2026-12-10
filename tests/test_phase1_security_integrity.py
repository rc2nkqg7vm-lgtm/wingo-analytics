"""Phase 1 TDD regression tests for security, ingest integrity, exports, logging, and SSRF."""

from __future__ import annotations

import io
import logging
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from core.ingest import normalize_records, read_uploaded_file
from core.validation import validate_records
from database.connection import scoped_connection
from database.repository import save_import_batch, save_records
from database.schema import initialize_schema
from exports.csv_export import export_normalized_csv
from exports.latex_report import generate_academic_latex
from exports.narrative_report import generate_academic_html
from operations.auth import RBACManager
from operations.backup_dr import BackupDRManager
from operations.parameters import ParameterManager


def _seed_api_db(dbp: Path) -> None:
    raw = pd.DataFrame(
        [
            {
                "channel_id": "synthetic_rng",
                "period": f"SYNTH{i:06d}",
                "number": i % 10,
                "big_small": "Big" if (i % 10) >= 5 else "Small",
                "colors": "red" if (i % 10) % 2 == 0 else "green",
                "timestamp": "2026-12-01T00:00:00+00:00",
            }
            for i in range(40)
        ]
    )
    norm, _ = normalize_records(raw)
    clean, _, _ = validate_records(norm)
    with scoped_connection(dbp, read_only=False) as conn:
        initialize_schema(conn)
        save_import_batch(
            conn,
            import_id="imp_p1",
            filename="seed.csv",
            rows_total=len(raw),
            rows_valid=len(clean),
            rows_excluded=0,
            source_type="synthetic",
            channel_id="synthetic_rng",
        )
        save_records(conn, "imp_p1", clean, channel_id="synthetic_rng")


def test_api_early_security_headers_metrics_auth_literal_and_kill_audit(tmp_path: Path) -> None:
    from api.server import create_app

    dbp = tmp_path / "p1_api.duckdb"
    _seed_api_db(dbp)
    pm = ParameterManager(dbp)
    rbac = RBACManager(dbp)
    admin = rbac.create_or_update_user("owner", "Admin", password="strong-admin-password-1")
    op = rbac.create_or_update_user("op", "Operator", password="strong-op-password-1")
    bm = BackupDRManager(db_path=dbp, backup_root=tmp_path / "backups")

    app = create_app(
        db_path=dbp,
        param_manager=pm,
        rbac_manager=rbac,
        backup_manager=bm,
        rate_limit_per_min=2,
    )
    client = TestClient(app)

    # 1. Early 403 / 429 must still carry security headers
    with patch.dict("os.environ", {"WINGO_TUNNEL_SHARED_SECRET": "top-secret-xyz"}):
        app_tunnel = create_app(
            db_path=dbp,
            param_manager=pm,
            rbac_manager=rbac,
            backup_manager=bm,
            rate_limit_per_min=2,
        )
        tc = TestClient(app_tunnel)
        r403 = tc.get("/health/live", headers={"CF-Connecting-IP": "1.2.3.4", "X-WinGo-Tunnel-Secret": "wrong"})
        assert r403.status_code == 403
        assert r403.headers.get("X-Content-Type-Options") == "nosniff"
        assert r403.headers.get("X-Frame-Options") == "DENY"

    # Rate limit hit -> 429 must include nosniff/deny headers too
    client.get("/api/v1/time")
    client.get("/api/v1/time")
    r429 = client.get("/api/v1/time")
    assert r429.status_code == 429
    assert r429.headers.get("X-Content-Type-Options") == "nosniff"
    assert r429.headers.get("X-Frame-Options") == "DENY"

    # 2. /metrics stays readable locally (Prometheus) and enforces Viewer auth behind proxy or hardened mode
    app_open_limit = create_app(
        db_path=dbp,
        param_manager=pm,
        rbac_manager=rbac,
        backup_manager=bm,
        rate_limit_per_min=100,
    )
    tc_auth = TestClient(app_open_limit)
    assert tc_auth.get("/metrics").status_code == 200
    assert tc_auth.get("/metrics", headers={"CF-Connecting-IP": "1.2.3.4"}).status_code == 401
    assert (
        tc_auth.get(
            "/metrics",
            headers={"CF-Connecting-IP": "1.2.3.4", "Authorization": f"Bearer {op['api_token']}"},
        ).status_code
        == 200
    )

    # 3. Literal validation rejects invalid Telegram mode & GPU mode
    a_hdr = {"Authorization": f"Bearer {admin['api_token']}"}
    assert tc_auth.post("/api/v1/telegram/mode", json={"mode": "bogus_mode"}, headers=a_hdr).status_code == 422
    assert tc_auth.post("/api/v1/training/live/start", json={"gpu_mode": "invalid_tier"}, headers=a_hdr).status_code == 422

    # 4. /api/v1/system/kill logs audit event cleanly before shutdown
    with patch("api.server.stop_all_processes", return_value={"ok": True}):
        r_kill = tc_auth.post("/api/v1/system/kill", headers=a_hdr)
        assert r_kill.status_code == 200
    with scoped_connection(dbp, read_only=True) as conn:
        rows = conn.execute("SELECT action, actor FROM audit_events WHERE action = 'system_kill'").fetchall()
    assert len(rows) == 1 and rows[0][1] == "owner"


def test_ssrf_url_validation_blocks_prefix_trick_and_metadata() -> None:
    from operations.notifications import validate_external_url

    assert validate_external_url("https://hooks.example.com/wingo") is True
    assert validate_external_url("http://localhost:8000/hook", allow_localhost=True) is True
    assert validate_external_url("http://localhost.attacker.com/hook", allow_localhost=True) is False
    assert validate_external_url("http://169.254.169.254/latest/meta-data", allow_localhost=True) is False
    assert validate_external_url("file:///etc/passwd", allow_localhost=True) is False


def test_alert_dispatcher_muted_extra_chat_survives_reload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from services import alert_dispatcher

    cfg_path = tmp_path / "notif.json"
    monkeypatch.setattr(alert_dispatcher, "CONFIG_PATH", cfg_path)
    monkeypatch.setattr(alert_dispatcher, "DEFAULT_EXTRA_CHATS", ["111222333"])

    disp = alert_dispatcher.AlertDispatcher(bot_token="tok", chat_id="owner1")
    assert "111222333" in disp.extra_chats
    assert alert_dispatcher.AlertDispatcher.remove_extra_chat("111222333") is True

    # Reloading and saving another field must NOT re-subscribe muted env extra chat
    alert_dispatcher.AlertDispatcher.save_config(telegram_mode="sniper_only")
    disp2 = alert_dispatcher.AlertDispatcher(bot_token="tok", chat_id="owner1")
    assert "111222333" not in disp2.extra_chats


def test_ingest_rejects_bool_preserves_clean_strings_and_validation_strips_scratch() -> None:
    csv_bytes = b"period,number,note\nP001,7,  =SUM(1+1)\nP002,True,ok\n"
    loaded = read_uploaded_file(io.BytesIO(csv_bytes), "upload.csv")
    # Upload formula neutralization handles leading whitespace too (unified OWASP rule)
    assert str(loaded.loc[0, "note"]).startswith("'")

    norm, _ = normalize_records(loaded)
    # Python/string boolean in 'number' must NOT coerce to digit 1
    assert pd.isna(norm.loc[1, "number"])

    clean, _, _ = validate_records(norm)
    for scratch_col in ("_raw_period", "_raw_number", "_raw_big_small", "_raw_colors", "_invalid_color_tokens"):
        assert scratch_col not in clean.columns

    # Formula neutralization happens on raw DataFrame export too
    raw_formula = pd.DataFrame([{"period": "P003", "number": 3, "note": "=SUM(1+1)"}])
    exported_csv = export_normalized_csv(raw_formula)
    assert b"'=SUM(1+1)" in exported_csv


def test_narrative_html_does_not_swallow_tables_and_latex_handles_nan() -> None:
    from core.analysis import run_full_analysis

    empty_like = pd.DataFrame(
        {
            "channel_id": ["default"] * 6,
            "period": [f"P{i:03d}" for i in range(6)],
            "number": [0, 2, 4, 6, 8, 1],
            "big_small": ["Small", "Small", "Small", "Big", "Big", "Small"],
            "colors": ["red", "red", "red", "red", "red", "green"],
            "timestamp": [f"2026-12-01T00:0{i}:00+00:00" for i in range(6)],
        }
    )
    clean, _, quality = validate_records(empty_like)
    analysis = run_full_analysis(clean)

    html_doc = generate_academic_html("test_ds", quality, analysis)
    assert "<h2>5. Research-Wide Multiple-Testing Control</h2>" in html_doc
    assert "<h2>1. Executive Summary</h2>" in html_doc
    assert "<h2>2. Data Integrity &amp; Sequence Contiguity Audit</h2>" in html_doc
    assert "<table>" in html_doc
    # Methodological Limitations section should not duplicate identical box outside section
    assert html_doc.count('class="disclaimer"') == 1

    # NaN in Wilson CI / missing dq_score must not produce literal [nan, nan] or None%
    analysis_nan = dict(analysis)
    analysis_nan["number_table"] = pd.DataFrame(
        [{"number": 0, "count": 0, "expected_count_if_uniform": 0.0, "observed_share": 0.0, "ci95_low": float("nan"), "ci95_high": float("nan"), "digit_p_holm": None}]
    )
    tex = generate_academic_latex("test_ds", {"rows_usable": 0, "quality_score": None}, analysis_nan)
    assert "None\\%" not in tex
    assert "[nan, nan]" not in tex


def test_logging_deduplicates_relative_log_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from core.logging_config import setup_production_logging

    monkeypatch.chdir(tmp_path)
    root = logging.getLogger()
    before = list(root.handlers)
    try:
        setup_production_logging("dedup_test", log_dir="rel_logs", attach_console=False)
        cnt1 = len(root.handlers)
        setup_production_logging("dedup_test", log_dir=Path("rel_logs").resolve(), attach_console=False)
        cnt2 = len(root.handlers)
        assert cnt1 == cnt2
    finally:
        for h in list(root.handlers):
            if h not in before:
                root.removeHandler(h)
                h.close()
