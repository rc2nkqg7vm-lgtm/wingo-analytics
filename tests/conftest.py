"""Shared pytest fixtures for WinGo Analytics tests."""

from __future__ import annotations

import gc
import os
from pathlib import Path

# Enforce single-threaded OpenMP / BLAS pools before native extensions load (prevents CI SIGABRT 134)
for _env_k, _env_v in (
    ("OMP_NUM_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("NUMEXPR_NUM_THREADS", "1"),
    ("VECLIB_MAXIMUM_THREADS", "1"),
    ("KMP_DUPLICATE_LIB_OK", "TRUE"),
):
    os.environ.setdefault(_env_k, _env_v)

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from core.ingest import make_synthetic_history, normalize_records  # noqa: E402
from core.validation import validate_records  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _shutdown_background_workers_after_session():
    """Stop any background trainer/fetcher/GPU worker threads before interpreter teardown."""
    yield
    try:
        import services.live_trainer as lt_mod

        with lt_mod._TRAINER_LOCK:
            trainers = list({*lt_mod._TRAINER_SINGLETONS.values(), *lt_mod._ACTIVE_TRAINERS})
            lt_mod._TRAINER_SINGLETONS.clear()
        for tr in trainers:
            try:
                tr.stop()
            except Exception:
                pass
    except Exception:
        pass

    try:
        import services.fetcher as f_mod

        with f_mod._GLOBAL_FETCHER_LOCK:
            fetchers = list(f_mod._FETCHERS_BY_DB.values())
            f_mod._FETCHERS_BY_DB.clear()
        for ft in fetchers:
            try:
                ft.stop()
            except Exception:
                pass
    except Exception:
        pass

    try:
        import compute.gpu_manager as gm_mod

        if gm_mod._MANAGER_SINGLETON is not None:
            gm_mod._MANAGER_SINGLETON.shutdown()
        gm_mod.safe_cuda_cleanup()
    except Exception:
        pass

    gc.collect()


@pytest.fixture(autouse=True)
def _isolate_runtime_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest):
    """Redirect stateful runtime files to tmp_path so tests never touch live DB/logs/checkpoints."""
    from analytics import ml_tiers
    from database import connection as db_conn
    from ml import live_predictor, scorecard as scorecard_mod
    from operations import process_control, watchdog
    from services import alert_dispatcher, mcp_hub, paper_trader, telegram_bot

    # Snapshot default anchored constants before isolation for tests verifying module defaults
    test_node = getattr(request, "node", None)
    test_name = getattr(test_node, "name", "")

    logs_dir = tmp_path / "logs"
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "models" / "checkpoints"
    db_path = tmp_path / "data" / "database" / "wingo_test.duckdb"

    monkeypatch.delenv("WINGO_DB_PATH", raising=False)
    monkeypatch.setattr(db_conn, "_DB_PATH", db_path)
    monkeypatch.setattr(ml_tiers, "_STOP_MARKER_PATH", logs_dir / ".stop_all")
    monkeypatch.setattr(process_control, "LOGS_DIR", logs_dir)
    monkeypatch.setattr(process_control, "PID_REGISTRY_PATH", logs_dir / "platform_pids.json")
    monkeypatch.setattr(process_control, "STOP_SENTINEL_PATH", logs_dir / ".stop_all")
    monkeypatch.setattr(watchdog, "HEARTBEAT_FILE", logs_dir / "heartbeat.json")
    if test_name != "test_service_default_paths_are_anchored_to_project_root":
        monkeypatch.setattr(alert_dispatcher, "CONFIG_PATH", data_dir / "notifications_config.json")
        monkeypatch.setattr(telegram_bot, "BOT_LOCK_PATH", data_dir / "telegram_bot.lock")
        monkeypatch.setattr(paper_trader, "LEDGER_PATH", data_dir / "paper_trading_ledger.json")
    monkeypatch.setattr(mcp_hub, "MCP_STATUS_CACHE", data_dir / "mcp_status_cache.json")
    monkeypatch.setattr(scorecard_mod, "SCORECARD_PATH", data_dir / "prediction_scorecard.json")
    monkeypatch.setattr(live_predictor, "CHECKPOINT_DIR", ckpt_dir)
    monkeypatch.setattr(live_predictor, "LIVE_FORECAST_JSON", ckpt_dir / "live_forecast_latest.json")
    # Provide realistic loopback Host header for Streamlit AppTest while keeping production guard fail-closed on empty headers
    monkeypatch.setenv("WINGO_PUBLIC_HARDENED", "0")
    try:
        import streamlit as _st

        if hasattr(_st, "context") and hasattr(type(_st.context), "headers"):
            monkeypatch.setattr(
                type(_st.context),
                "headers",
                property(lambda _self: {"Host": "127.0.0.1:8501"}),
                raising=False,
            )
    except Exception:
        pass

    monkeypatch.setattr(scorecard_mod.PredictionScorecardLedger, "_instance", None)
    monkeypatch.setattr(paper_trader.PaperTradingEngine, "_instance", None)
    monkeypatch.setattr(mcp_hub.MultiMCPHub, "_instance", None)
    ml_tiers._GPU_STOP_EVENT.clear()

    yield

    try:
        import services.live_trainer as lt_mod

        with lt_mod._TRAINER_LOCK:
            trainers = list({*lt_mod._TRAINER_SINGLETONS.values(), *lt_mod._ACTIVE_TRAINERS})
            lt_mod._TRAINER_SINGLETONS.clear()
        for tr in trainers:
            try:
                tr.stop()
            except Exception:
                pass
    except Exception:
        pass
    try:
        import services.fetcher as f_mod

        with f_mod._GLOBAL_FETCHER_LOCK:
            fetchers = list(f_mod._FETCHERS_BY_DB.values())
            f_mod._FETCHERS_BY_DB.clear()
        for ft in fetchers:
            try:
                ft.stop()
            except Exception:
                pass
    except Exception:
        pass
    ml_tiers._GPU_STOP_EVENT.clear()


@pytest.fixture()
def sample_df() -> pd.DataFrame:
    """200 synthetic records (seed=7), raw — not yet normalized."""
    return make_synthetic_history(200, seed=7)


@pytest.fixture()
def small_df() -> pd.DataFrame:
    """20 synthetic records (seed=99), raw."""
    return make_synthetic_history(20, seed=99)


@pytest.fixture()
def empty_df() -> pd.DataFrame:
    """DataFrame with the correct columns but zero rows."""
    return pd.DataFrame(columns=["period", "number", "big_small", "colors"])


@pytest.fixture()
def validated_df(sample_df: pd.DataFrame) -> pd.DataFrame:
    """sample_df run through normalize → validate; only the clean frame."""
    normalized, _notes = normalize_records(sample_df)
    clean, _issues, _summary = validate_records(normalized)
    return clean
