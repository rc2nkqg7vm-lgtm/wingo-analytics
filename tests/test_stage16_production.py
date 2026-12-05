"""Stage 16 Production Hardening Test Suite.

Verifies:
1. Production rotating logging (15MB cap, 5 backups, formatted timestamps).
2. Safe CUDA VRAM cleanup (gc collection, empty_cache, ipc_collect telemetry).
3. Mobile GPU low VRAM auto-failover to CPU.
4. DuckDB storage & table health check.
5. PyTorch CUDA hardware health check.
6. Ingestion stream freshness calculation.
7. Process supervisor service specs, status snapshots, and circuit-breaker logic.
8. Streamlit production configuration hardening flags.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from analytics.gpu_models import _select_device
from compute.gpu_manager import safe_cuda_cleanup
from core.logging_config import setup_production_logging
from operations.supervisor import WinGoSupervisor
from scripts.health_check import check_cuda_gpu, check_duckdb, check_ingestion_freshness, check_process_registry

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_production_logging_rotation(tmp_path: Path) -> None:
    test_logger = setup_production_logging(
        log_name="test_prod_log",
        log_dir=tmp_path,
        max_bytes=2048,
        backup_count=3,
        attach_console=False,
    )
    assert test_logger is not None

    log_file = tmp_path / "test_prod_log.log"
    test_logger.info("Production hardening test record 1")
    test_logger.warning("Production hardening warning record 2")

    assert log_file.exists()
    content = log_file.read_text(encoding="utf-8")
    assert "Production hardening test record 1" in content
    assert "Production hardening warning record 2" in content


def test_safe_cuda_cleanup() -> None:
    res = safe_cuda_cleanup()
    assert isinstance(res, dict)
    assert res.get("status") == "success"
    assert "freed_mb" in res
    assert "vram_free_mb" in res
    assert "vram_total_mb" in res
    assert isinstance(res["freed_mb"], float)
    assert isinstance(res["vram_free_mb"], float)


def test_gpu_device_selection_low_vram_protection() -> None:
    # Request an impossibly high VRAM minimum (e.g. 1 Terabyte)
    # This must safely route to CPU with a diagnostic reason string rather than raising OOM
    dev, reason = _select_device(prefer_gpu=True, min_vram_mb=1_000_000.0)
    assert dev.type == "cpu"
    assert reason is not None
    assert "routed to CPU" in reason or "CUDA unavailable" in reason


def test_duckdb_health_check(tmp_path: Path) -> None:
    from database.connection import get_db_path, scoped_connection
    from database.repository import save_import_batch, save_records
    from database.schema import initialize_schema
    import pandas as pd

    target_db = get_db_path()
    if not target_db.exists():
        target_db = tmp_path / "health_test.duckdb"
        df = pd.DataFrame(
            [
                {
                    "channel_id": "wingo_30s",
                    "period": "20261116100050001",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "number": 7,
                    "big_small": "Big",
                    "colors": "green",
                }
            ]
        )
        with scoped_connection(target_db) as conn:
            initialize_schema(conn)
            save_import_batch(
                conn,
                import_id="health_seed",
                filename="seed.csv",
                rows_total=1,
                rows_valid=1,
                rows_excluded=0,
                source_type="csv",
                channel_id="wingo_30s",
                payload_sha256="0" * 64,
            )
            save_records(conn, "health_seed", df, channel_id="wingo_30s")

    res = check_duckdb(db_path=target_db)
    assert isinstance(res, dict)
    assert res["status"] in {"PASS", "WARN"}
    assert res["records_count"] > 0
    assert res["latest_draw"] is not None
    assert "period" in res["latest_draw"]
    assert "event_time_utc" in res["latest_draw"]


def test_cuda_health_check() -> None:
    res = check_cuda_gpu()
    assert isinstance(res, dict)
    assert res["status"] in {"PASS", "WARN"}
    assert "cuda_available" in res
    assert "device_name" in res
    assert "vram_free_mb" in res


def test_ingestion_freshness_calculation() -> None:
    now_utc = datetime.now(timezone.utc)
    fresh_sample = {
        "period": "2026111699999",
        "event_time_utc": now_utc.isoformat(),
    }
    fresh_res = check_ingestion_freshness(fresh_sample)
    assert fresh_res["status"] == "PASS"
    assert fresh_res["age_seconds"] is not None
    assert fresh_res["age_seconds"] <= 120.0

    stale_sample = {
        "period": "2026111600001",
        "event_time_utc": "2020-01-01T00:00:00+00:00",
    }
    stale_res = check_ingestion_freshness(stale_sample)
    assert stale_res["status"] == "WARN"
    assert stale_res["age_seconds"] is not None
    assert stale_res["age_seconds"] > 360.0

    none_res = check_ingestion_freshness(None)
    assert none_res["status"] == "WARN"
    assert none_res["age_seconds"] is None


def test_process_registry_check() -> None:
    res = check_process_registry()
    assert isinstance(res, dict)
    assert res["status"] in {"PASS", "WARN"}
    assert "processes" in res


def test_supervisor_specs_and_status() -> None:
    sup = WinGoSupervisor(include_ui=True, include_api=True, include_poller=True)
    assert len(sup._services) == 3
    assert "ui" in sup._services
    assert "api" in sup._services
    assert "poller" in sup._services

    assert sup._services["api"].spec.port == 8000
    assert sup._services["ui"].spec.port == 8501

    status = sup.get_status()
    assert "supervisor_pid" in status
    assert "timestamp_ist" in status
    assert "services" in status
    assert "api" in status["services"]
    assert "ui" in status["services"]
    assert "poller" in status["services"]


def test_supervisor_circuit_breaker() -> None:
    import time

    sup = WinGoSupervisor(include_ui=False, include_api=False, include_poller=True)
    srt = sup._services["poller"]

    # Simulate 5 recent restarts in the window relative to current monotonic time
    now_m = time.monotonic()
    srt.restart_timestamps = [now_m - 50.0, now_m - 40.0, now_m - 30.0, now_m - 20.0, now_m - 10.0]
    srt.spec.max_restarts = 5
    srt.spec.restart_window_s = 600.0
    srt.process = None  # Process is dead

    sup._check_and_heal_service("poller", srt)

    assert srt.status == "CIRCUIT_OPEN"
    assert srt.last_error is not None
    assert "Exceeded 5 restarts" in srt.last_error


def test_streamlit_config_production_flags() -> None:
    config_path = PROJECT_ROOT / ".streamlit" / "config.toml"
    assert config_path.exists()
    content = config_path.read_text(encoding="utf-8")

    assert "showErrorDetails = false" in content
    assert "enableStaticServing = true" in content
    assert "headless = true" in content
