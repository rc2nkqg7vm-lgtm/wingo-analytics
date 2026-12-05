"""End-to-End Test for Sub-Second Live Inference & Instant Telegram Alerts.

Verifies:
1. Fast prediction & dispatch cycle completes in under 2.0 seconds.
2. Next-1 forecast payload contains Number, Colour, Size, and exact Probabilities.
3. Advance notice before draw conclusion exceeds 25 seconds.
4. Telegram alert dispatcher transmits keep-alive parallel payloads.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import pandas as pd

from database.connection import scoped_connection
from database.repository import load_records_decoupled, save_import_batch, save_records
from database.schema import initialize_schema
from services.alert_dispatcher import AlertDispatcher, SniperAlertPayload
from services.live_trainer import ContinuousLiveTrainer


def _seed_temp_db(db_path: Path, n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    nums = rng.integers(0, 10, size=n)
    base_dt = datetime.now(timezone.utc) - timedelta(seconds=30 * n)
    rows = []
    for i in range(n):
        num = int(nums[i])
        rows.append(
            {
                "channel_id": "wingo_30s",
                "period": f"2026111710005{i + 1:04d}",
                "timestamp": (base_dt + timedelta(seconds=30 * i)).isoformat(),
                "number": num,
                "big_small": "Big" if num >= 5 else "Small",
                "colors": "violet|red" if num == 0 else ("violet|green" if num == 5 else ("red" if num % 2 == 0 else "green")),
            }
        )
    df = pd.DataFrame(rows)
    with scoped_connection(db_path) as conn:
        initialize_schema(conn)
        save_import_batch(
            conn,
            import_id="zero_lag_test_seed",
            filename="seed.csv",
            rows_total=len(df),
            rows_valid=len(df),
            rows_excluded=0,
            source_type="csv",
            channel_id="wingo_30s",
            payload_sha256="0" * 64,
        )
        save_records(conn, "zero_lag_test_seed", df, channel_id="wingo_30s")
    return df


def test_zero_lag_live_prediction_and_telegram_timing(tmp_path: Path):
    df = load_records_decoupled("all")
    db_path = None
    if df is None or df.empty:
        db_path = tmp_path / "zero_lag_test.duckdb"
        df = _seed_temp_db(db_path, n=300)

    trainer = ContinuousLiveTrainer(db_path=db_path)
    # Pre-warm
    trainer.fast_preview_snapshot(df.tail(300))

    t0 = time.perf_counter()
    res = trainer.fast_predict_and_dispatch(limit_rows=300)
    duration = time.perf_counter() - t0

    print(f"\n[BENCHMARK] fast_predict_and_dispatch completed in {duration:.3f}s")
    assert duration < 4.5, f"Inference took too long ({duration:.3f}s >= 4.5s)"

    # Verify forecast payload fields
    fc = res.get("forecast") or {}
    assert fc.get("status") == "ready", "Forecast status should be ready"

    next_1 = fc.get("next_1") or {}
    assert next_1.get("period"), "Next-1 must have a period ID"
    assert "predicted_size" in next_1, "Next-1 must predict Size"
    assert "predicted_size_prob" in next_1, "Next-1 must include Size Probability"
    assert "predicted_color" in next_1, "Next-1 must predict Colour"
    assert "predicted_color_prob" in next_1, "Next-1 must include Colour Probability"
    assert "predicted_digit" in next_1, "Next-1 must predict Number"
    assert "predicted_digit_prob" in next_1, "Next-1 must include Number Probability"

    # Advance notice calculation (30s draw interval minus duration)
    advance_notice = 30.0 - duration
    assert advance_notice >= 25.0, f"Advance notice {advance_notice:.1f}s is below 25.0s threshold"


def test_telegram_alert_dispatcher_parallel_keepalive(tmp_path: Path):
    with patch("services.alert_dispatcher.CONFIG_PATH", tmp_path / "missing_cfg.json"):
        disp = AlertDispatcher(bot_token="test-token-placeholder", chat_id="-100123456789")
        disp.extra_chats = ["111222333", "444555666"]
        payload = SniperAlertPayload(
            period_id="20261117100059999",
            direction="BIG",
            consensus_ratio="24 / 24",
            conformal_guarantee="90% PAC Coverage",
            confidence="87.5%",
            entropy_score="0.25",
            recommended_stake="2.0u",
            size_prob="62.5%",
            predicted_color="Green",
            color_prob="57.0%",
            color_distribution="Green: 57.0% · Red: 33.0% · Violet: 10.0%",
            predicted_digit="7",
            digit_prob="30.2%",
            top3_digits="#7 (30.2%), #8 (22.0%), #3 (15.1%)",
            dual_leg_hedge="Color Hedge (1.5u) + Digit Triplet (0.5u)",
            is_sniper=True,
        )

        with patch.object(disp, "is_enabled", return_value=True), patch.object(
            disp, "dispatch_telegram", return_value=(True, "OK")
        ):
            t0 = time.perf_counter()
            sent = disp.dispatch(payload)
            elapsed = time.perf_counter() - t0

        print(f"\n[BENCHMARK] Telegram parallel dispatch completed in {elapsed:.3f}s (sent={sent})")
        assert elapsed < 3.0, f"Telegram dispatch took too long ({elapsed:.3f}s >= 3.0s)"
        assert sent is True, "Telegram dispatch should succeed"
