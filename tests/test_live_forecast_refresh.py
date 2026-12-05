"""Tests for Live Forecast Real-Time Staleness Detection, Auto-Refresh & Background Worker Lifecycle."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from services.live_trainer import ContinuousLiveTrainer
from time_service.clock import now_ist


def make_dummy_history(n: int = 100, start_period: int = 20261116100050000) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    nums = rng.integers(0, 10, size=n)
    rows: list[dict[str, Any]] = []
    base_dt = now_ist() - timedelta(seconds=30 * n)
    for i in range(n):
        p = str(start_period + i)
        dt = base_dt + timedelta(seconds=30 * i)
        num = int(nums[i])
        bs = "Big" if num >= 5 else "Small"
        color = "Green" if num % 2 != 0 else "Red"
        rows.append({
            "channel_id": "wingo_30s",
            "period": p,
            "timestamp": dt,
            "number": num,
            "big_small": bs,
            "colors": color,
            "source": "live_test",
        })
    return pd.DataFrame(rows)


def test_is_snapshot_stale_none_or_empty(tmp_path: Path) -> None:
    db = tmp_path / "test_stale.duckdb"
    trainer = ContinuousLiveTrainer(db_path=db)

    assert trainer.is_snapshot_stale(None) is True
    assert trainer.is_snapshot_stale({}) is True
    assert trainer.is_snapshot_stale({"forecast": {}}) is True
    assert trainer.is_snapshot_stale({"forecast": {"next_1": {}}}) is True


def test_is_snapshot_stale_past_period(tmp_path: Path) -> None:
    db = tmp_path / "test_stale.duckdb"
    trainer = ContinuousLiveTrainer(db_path=db)

    snap = {
        "status": "ready",
        "generated_at_ist": now_ist().strftime("%Y-%m-%d %H:%M:%S IST"),
        "forecast": {
            "latest_settled_period": "20261116100050100",
            "next_1": {"period": "20261116100050101"},
        },
    }

    # If the active draw in DB/fetcher is already period 50101, next_1 (50101) has finished or is concluding
    assert trainer.is_snapshot_stale(snap, latest_period="20261116100050101") is True
    assert trainer.is_snapshot_stale(snap, latest_period="20261116100050102") is True

    # If the latest settled draw is period 50100, next_1 (50101) is active and fresh
    assert trainer.is_snapshot_stale(snap, latest_period="20261116100050100") is False


def test_is_snapshot_stale_timestamp_expiration(tmp_path: Path) -> None:
    db = tmp_path / "test_stale.duckdb"
    trainer = ContinuousLiveTrainer(db_path=db)

    old_dt = now_ist() - timedelta(seconds=120)
    old_snap = {
        "status": "ready",
        "generated_at_ist": old_dt.strftime("%Y-%m-%d %H:%M:%S IST"),
        "forecast": {
            "latest_settled_period": "20261116100050100",
            "next_1": {"period": "20261116100050101"},
        },
    }

    # Even without latest_period, 120s old snapshot must be classified as stale for 30s game
    assert trainer.is_snapshot_stale(old_snap, max_age_seconds=60.0) is True


def test_get_or_refresh_snapshot_fast_preview(tmp_path: Path) -> None:
    db = tmp_path / "test_refresh.duckdb"
    trainer = ContinuousLiveTrainer(db_path=db)
    df = make_dummy_history(n=60, start_period=20261116100050000)

    # Initial call on empty snapshot path must generate fresh snapshot
    snap = trainer.get_or_refresh_snapshot(df, latest_period="20261116100050059")
    assert snap is not None
    assert snap.get("status") in {"ready", "completed"}
    fc = snap.get("forecast") or {}
    assert fc.get("next_1") is not None
    # The predicted next_1 period must be valid and >= the upcoming round
    pred_p = str(fc.get("next_1", {}).get("period"))
    assert len(pred_p) >= 15
    assert int(pred_p) >= 20261116100050060


def test_ensure_running_lifecycle(tmp_path: Path) -> None:
    db = tmp_path / "test_lifecycle.duckdb"
    trainer = ContinuousLiveTrainer(db_path=db)

    try:
        assert trainer.get_status()["is_running"] is False
        started = trainer.ensure_running(auto_learn=True)
        assert started is True
        assert trainer.get_status()["is_running"] is True

        # Second call should recognize existing thread without duplicate
        again = trainer.ensure_running(auto_learn=True)
        assert again is True
    finally:
        trainer.stop()
        assert trainer.get_status()["is_running"] is False
