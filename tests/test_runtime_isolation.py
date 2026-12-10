"""Regression tests for Phase 0 runtime path isolation and DuckDB lock safety."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest


def test_get_db_path_honors_wingo_db_path_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """get_db_path() must honor WINGO_DB_PATH when set in the environment."""
    from database import connection as db_conn

    custom_db = (tmp_path / "custom_env.duckdb").resolve()
    monkeypatch.setenv("WINGO_DB_PATH", str(custom_db))
    assert db_conn.get_db_path() == custom_db


def test_scoped_connection_rw_fallback_acquires_ipc_lock(tmp_path: Path) -> None:
    """When read_only=True hits a same-process RW conflict, scoped_connection must serialize via ipc_lock."""
    import duckdb
    from database import connection as db_conn

    dbp = tmp_path / "lock_fallback.duckdb"
    lock_entered: list[Path] = []
    orig_ipc = db_conn.ipc_lock

    def _spy_ipc(db_path=None, *, timeout=8.0):
        lock_entered.append(Path(db_path) if db_path else db_conn.get_db_path())
        return orig_ipc(db_path, timeout=timeout)

    class _DummyConn:
        def close(self) -> None:
            return None

    calls = {"n": 0}

    def _fake_retry(target_path, *, read_only=False, timeout=8.0, **kwargs):
        calls["n"] += 1
        if read_only:
            raise duckdb.ConnectionException("Unique file handle conflict: different configuration")
        return _DummyConn()

    with patch.object(db_conn, "ipc_lock", side_effect=_spy_ipc), patch.object(
        db_conn, "_connect_with_retry", side_effect=_fake_retry
    ):
        # Write dummy file so exists() passes
        dbp.write_bytes(b"")
        with db_conn.scoped_connection(dbp, read_only=True) as conn:
            assert isinstance(conn, _DummyConn)

    assert len(lock_entered) == 1
    assert lock_entered[0].resolve() == dbp.resolve()


def test_service_default_paths_are_anchored_to_project_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Service default data files must resolve inside the repo root even when CWD changes."""
    from services import alert_dispatcher, paper_trader, telegram_bot

    monkeypatch.chdir(tmp_path)
    expected_root = Path(__file__).resolve().parent.parent

    assert alert_dispatcher.CONFIG_PATH.is_absolute()
    assert alert_dispatcher.CONFIG_PATH.parent.parent == expected_root
    assert paper_trader.DEFAULT_LEDGER_PATH.is_absolute()
    assert paper_trader.DEFAULT_LEDGER_PATH.parent.parent == expected_root
    assert telegram_bot.DEFAULT_BOT_LOCK_PATH.is_absolute()
    assert telegram_bot.DEFAULT_BOT_LOCK_PATH.parent.parent == expected_root
    assert not (tmp_path / "data").exists()


def test_conftest_isolation_prevents_repo_stop_marker_creation() -> None:
    """Calling trainer stop helpers inside tests must not touch repo logs/.stop_all."""
    from analytics import ml_tiers

    repo_root = Path(__file__).resolve().parent.parent
    repo_stop_marker = repo_root / "logs" / ".stop_all"
    had_marker = repo_stop_marker.exists()

    ml_tiers.request_gpu_stop()
    try:
        assert ml_tiers._STOP_MARKER_PATH != repo_stop_marker
        assert repo_stop_marker.exists() == had_marker
    finally:
        ml_tiers.clear_gpu_stop()
