"""Enterprise Grade Production Verification Test Suite.

Verifies:
1. Enterprise security: zero-leak secret masking and log message sanitization.
2. High-entropy cryptographically secure token generation.
3. Structured JSONL logging (ECS/SIEM format) with sanitized payloads.
4. Enterprise HTTP security headers (CSP, HSTS, X-Frame-Options, Permissions-Policy).
5. DuckDB WAL checkpointing and database compaction.
6. Backup retention pruning and automated storage lifecycle.
7. Watchdog atomic heartbeat file and dead-man switch evaluation.
8. Prometheus metrics exposition schema.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

from fastapi.testclient import TestClient

from api.server import create_app
from core.logging_config import setup_production_logging
from core.security import generate_enterprise_token, mask_secret_string, mask_sensitive_data, sanitize_log_message
from database.connection import checkpoint_db, get_db_path
from operations.backup_dr import BackupDRManager
from operations.watchdog import WatchdogManager
from services.system_monitor import render_prometheus_metrics

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_security_secret_masking() -> None:
    # 1. Direct secret string masking
    short_sec = "secret"
    assert mask_secret_string(short_sec) == "********"

    long_sec = "super_long_secret_api_key_value_12345"
    masked = mask_secret_string(long_sec, keep_start=4, keep_end=4)
    assert masked.startswith("supe...")
    assert masked.endswith("...2345")
    assert "[REDACTED]" in masked

    # 2. Dictionary recursive secret masking
    payload = {
        "user": "analyst",
        "password": "ClearTextPassword123!",
        "api_token": "wg_secret_token_abcdef1234567890",
        "nested": {
            "auth_bearer": "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9",
            "safe_metric": 42.5,
        },
        "items": ["token=abc12345678", "normal_value"],
    }
    sanitized = mask_sensitive_data(payload)
    assert sanitized["user"] == "analyst"
    assert "ClearText" not in sanitized["password"]
    assert "abcdef" not in sanitized["api_token"]
    assert "eyJhbG" not in sanitized["nested"]["auth_bearer"]
    assert sanitized["nested"]["safe_metric"] == 42.5


def test_sanitize_log_message() -> None:
    raw = "User login failed with Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9 and token=very_secret_pass"
    cleaned = sanitize_log_message(raw)
    assert "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9" not in cleaned
    assert "very_secret_pass" not in cleaned
    assert "Bearer" in cleaned


def test_enterprise_token_generation() -> None:
    tok = generate_enterprise_token(prefix="wg_test_")
    assert tok.startswith("wg_test_")
    assert len(tok) >= 48


def test_structured_jsonl_logging(tmp_path: Path) -> None:
    logger = setup_production_logging(
        log_name="enterprise_audit",
        log_dir=tmp_path,
        max_bytes=4096,
        backup_count=2,
        attach_console=False,
        enable_jsonl=True,
    )
    secret_text = "Bearer super_confidential_bearer_token_xyz"
    logger.info("Audit check with %s", secret_text)

    jsonl_file = tmp_path / "enterprise_audit.jsonl"
    assert jsonl_file.exists()

    lines = [line.strip() for line in jsonl_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) >= 1

    entry = json.loads(lines[-1])
    assert "timestamp_utc" in entry
    assert "timestamp_ist" in entry
    assert entry["level"] == "INFO"
    assert "super_confidential_bearer_token_xyz" not in entry["message"]
    assert "[REDACTED]" in entry["message"] or "Bearer" in entry["message"]


def test_api_enterprise_security_headers() -> None:
    app = create_app()
    client = TestClient(app)

    resp = client.get("/health")
    assert resp.status_code == 200

    # Enterprise Security Headers Audit
    headers = resp.headers
    assert headers.get("X-Content-Type-Options") == "nosniff"
    assert headers.get("X-Frame-Options") == "DENY"
    assert "max-age=31536000" in headers.get("Strict-Transport-Security", "")
    assert "default-src 'self'" in headers.get("Content-Security-Policy", "")
    assert headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
    assert "camera=()" in headers.get("Permissions-Policy", "")
    assert headers.get("X-XSS-Protection") == "1; mode=block"


def test_duckdb_wal_checkpoint() -> None:
    db_file = get_db_path()
    ok = checkpoint_db(db_file)
    assert ok is True


def test_backup_retention_pruning(tmp_path: Path) -> None:
    backup_dir = tmp_path / "dr_snapshots"
    backup_dir.mkdir(parents=True, exist_ok=True)

    # Create 8 mock snapshot directories
    for i in range(8):
        snap = backup_dir / f"bkp_20261116_{i:04d}"
        snap.mkdir()
        (snap / "manifest.json").write_text("{}", encoding="utf-8")
        time.sleep(0.01)

    mgr = BackupDRManager(backup_root=backup_dir)
    pruned = mgr.prune_old_backups(keep_count=3)

    assert len(pruned) == 5
    remaining = [p.name for p in backup_dir.iterdir() if p.is_dir()]
    assert len(remaining) == 3


def test_watchdog_dead_man_switch() -> None:
    wd = WatchdogManager()
    wd.register_component("test_worker", stall_timeout_seconds=30.0)
    wd.heartbeat("test_worker")

    snapshot = wd.write_heartbeat_snapshot()
    assert snapshot["operational_mode"] in {"NORMAL", "DEGRADED"}
    assert "timestamp_utc" in snapshot

    # Check dead-man switch with healthy threshold
    dms = WatchdogManager.check_dead_man_switch(threshold_seconds=10.0)
    assert dms["alive"] is True
    assert dms["age_seconds"] is not None
    assert dms["age_seconds"] <= 2.0

    # Check dead-man switch with impossibly low threshold to simulate timeout
    dms_timeout = WatchdogManager.check_dead_man_switch(threshold_seconds=-1.0)
    assert dms_timeout["alive"] is False


def test_prometheus_metrics_schema() -> None:
    metrics_text = render_prometheus_metrics()
    assert "wingo_uptime_seconds" in metrics_text
    assert "wingo_process_rss_bytes" in metrics_text
    assert "wingo_cpu_percent" in metrics_text
    assert "wingo_gpu_available" in metrics_text
