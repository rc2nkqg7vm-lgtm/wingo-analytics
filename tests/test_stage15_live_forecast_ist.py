"""Stage 15 Verification Suite: Live Next-1/Next-5 Forecasting, IST Clock, Multi-Param Markov, 22-Family GPU Tiers & Process Control."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import torch

from analytics.ml_tiers import (
    ML_SCALE_TIERS,
    USER_GPU_MODES,
    build_family_hyperparams,
    clear_gpu_stop,
    normalize_ml_scale_tier,
)
from api.server import create_app
from core.ingest import make_synthetic_history, normalize_records
from ingestion.sources import build_default_source_registry
from ml.live_predictor import (
    LivePredictionEngine,
    compute_gpu_live_report,
    compute_sniper_optimization,
)
from ml.markov_model import MultiParamMarkovModel
from ml.registry_models import MODEL_CATALOG, build_model_by_family
from operations.parameters import ParameterManager
from operations.process_control import (
    clear_stop_sentinel,
    get_system_processes_status,
    is_stop_sentinel_active,
    register_process,
    stop_all_processes,
    unregister_process,
)
from services.fetcher import WinGoDataFetcher
from services.live_trainer import ContinuousLiveTrainer
from time_service.clock import (
    IST_DISPLAY_LABEL,
    filter_frame_by_ist_window,
    format_frame_timestamps_ist,
    format_ist_timestamp,
    to_ist,
)


def test_ist_conversion_and_window_filtering() -> None:
    utc_dt = datetime(2026, 11, 12, 0, 0, 0, tzinfo=timezone.utc)
    ist_dt = to_ist(utc_dt)
    assert ist_dt is not None
    assert ist_dt.hour == 5 and ist_dt.minute == 30
    assert format_ist_timestamp(utc_dt) == "2026-11-12 05:30:00 IST"

    raw_df = make_synthetic_history(n=30, seed=7)
    raw_df["timestamp_utc"] = pd.date_range("2026-11-12T00:00:00Z", periods=len(raw_df), freq="30s")
    df, _ = normalize_records(raw_df, default_channel_id="wingo_30s")
    fmt_df = format_frame_timestamps_ist(df)
    assert "timestamp_ist" in fmt_df.columns
    assert str(fmt_df["timestamp_ist"].iloc[0]) == "2026-11-12 05:30:00 IST"

    filtered, meta = filter_frame_by_ist_window(df, window="all")
    assert len(filtered) == 30
    assert meta["timezone"] == IST_DISPLAY_LABEL


def test_live_source_registry_excludes_simulation_by_default(tmp_path: Path) -> None:
    live_sources = build_default_source_registry()
    assert not any(s.source_type == "simulation" for s in live_sources)

    test_sources = build_default_source_registry(include_simulation_fallback=True)
    assert any(s.source_id == "offline_replay_fallback" for s in test_sources)

    db_path = tmp_path / "live_fail_closed.duckdb"
    fetcher = WinGoDataFetcher(mode="yaarwin", yaarwin_type_id=30, db_path=db_path)
    # Fail closed cleanly when upstream HTTP methods fail in test sandbox
    fetcher._fetch_yaarwin_data = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("network_offline"))  # type: ignore[method-assign]
    fetcher._fetch_http_data = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("network_offline"))  # type: ignore[method-assign]
    res = fetcher.tick_once()
    assert res["success"] is False
    assert res["records_added"] == 0


def test_gpu_modes_and_22_model_catalog_build_and_fit() -> None:
    assert USER_GPU_MODES == ("default", "pro", "high_performance")
    assert normalize_ml_scale_tier("Pro Mode") == "pro"
    assert normalize_ml_scale_tier("High Performance") == "high_performance"
    assert len(MODEL_CATALOG) >= 22
    assert "deep_tfgated" in MODEL_CATALOG
    assert "deep_kan" in MODEL_CATALOG

    hp_def = build_family_hyperparams("default", "deep_resnet")
    hp_high = build_family_hyperparams("high_performance", "deep_resnet")
    assert hp_high["hidden_dim"] > hp_def["hidden_dim"]
    assert hp_high["depth"] > hp_def["depth"]
    assert hp_high["epochs"] > hp_def["epochs"]
    assert ML_SCALE_TIERS["high_performance"]["xgb_estimators"] > ML_SCALE_TIERS["default"]["xgb_estimators"]

    clear_gpu_stop()
    rng = np.random.default_rng(12)
    X = rng.normal(size=(90, 24)).astype(np.float32)
    y = (rng.uniform(size=90) >= 0.5).astype(np.int64)
    X_seq = rng.normal(size=(90, 24, 16)).astype(np.float32)

    for fid in ("markov_multi_param", "deep_bilstm_attn", "deep_mlp_mixer", "deep_multitask_digit"):
        est = build_model_by_family(fid, hyperparams={"hidden_dim": 64, "depth": 1, "epochs": 2, "batch_size": 32}, prefer_gpu=torch.cuda.is_available())
        if MODEL_CATALOG[fid].supports_sequence:
            est.fit(X, y, X_seq=X_seq)
            probs = est.predict_proba(X[:10], X_seq=X_seq[:10])
        else:
            est.fit(X, y)
            probs = est.predict_proba(X[:10])
        assert probs.shape == (10, 2)
        assert np.all(np.isfinite(probs))
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)


def test_multi_param_markov_horizon_coherence() -> None:
    rng = np.random.default_rng(101)
    digits = rng.integers(0, 10, size=320)
    mk = MultiParamMarkovModel(max_order=4, alpha=1.2, decay_halflife=200, temperature=1.0, calibrate_constants=True)
    mk.fit_sequence(digits)
    horizons = mk.predict_horizon(digits, steps=5)
    assert len(horizons) == 5
    for idx, h in enumerate(horizons, start=1):
        assert h["step"] == idx
        dp = np.asarray(h["digit_probs"])
        assert dp.shape == (10,)
        assert abs(float(dp.sum()) - 1.0) < 1e-5
        assert abs((h["big_prob"] + h["small_prob"]) - 1.0) < 1e-5
        assert abs((h["red_prob"] + h["green_prob"]) - 1.0) < 1e-5
        assert 0 <= h["predicted_digit"] <= 9
        assert h["predicted_size"] in {"Big", "Small"}


def test_live_prediction_engine_and_gpu_report() -> None:
    clear_gpu_stop()
    df = make_synthetic_history(n=260, seed=42, channel_id="wingo_30s")
    report = compute_gpu_live_report(df, prefer_gpu=torch.cuda.is_available())
    assert report["status"] == "ready"
    assert report["total_records"] == 260
    assert len(report["digit_frequencies"]) == 10
    assert len(report["lag_autocorrelations"]) == 10

    engine = LivePredictionEngine(gpu_mode="default", prefer_gpu=torch.cuda.is_available())
    fit_res = engine.fit_all(df)
    assert fit_res["status"] == "completed"
    assert fit_res["total_parameters"] > 10_000

    pred_bundle = engine.predict_next_5(df)
    assert pred_bundle["status"] == "ready"
    assert pred_bundle["timezone"] == IST_DISPLAY_LABEL
    preds = pred_bundle["predictions"]
    assert len(preds) == 5
    periods = [p["period"] for p in preds]
    assert len(set(periods)) == 5
    for p in preds:
        assert str(p["expected_draw_time_ist"]).endswith("IST")
        assert abs((p["prob_big"] + p["prob_small"]) - 1.0) < 1e-3
        assert abs(sum(p["digit_probs"]) - 1.0) < 1e-3
        assert "Null" in p["reference_basis"] or "Markov" in p["reference_basis"]

    assert "sniper_optimization" in pred_bundle
    assert pred_bundle["sniper_optimization"]["status"] == "ready"


def test_quantum_sniper_and_progression_plan() -> None:
    sample_next1 = {
        "period": "20261116100050100",
        "predicted_size": "Big",
        "predicted_size_prob": 0.65,
        "prob_big": 0.65,
        "prob_small": 0.35,
        "predicted_color": "Green",
        "predicted_digit": 7,
    }
    sample_votes = [
        {"family_id": f"m_{i}", "call_size": "Big" if i < 20 else "Small", "prob_big": 0.70 if i < 20 else 0.40}
        for i in range(24)
    ]
    sample_patterns = {
        "size_streak": {"label": "Big", "length": 5, "is_dragon": True},
        "ping_pong": {"length": 1, "is_active": False},
        "coldest_omission": 16,
    }
    res = compute_sniper_optimization(
        sample_next1,
        sample_votes,
        sample_patterns,
        bankroll=10_000,
        base_unit=200,
    )
    assert res["status"] == "ready"
    assert res["is_sniper_active"] is True
    assert res["model_agreement_count"] == 20
    assert res["total_models_voting"] == 24
    assert res["model_agreement_pct"] == round(20 / 24 * 100.0, 1)
    assert res["sniper_score"] >= 80.0
    assert "ULTRA SNIPER" in res["sniper_tier"] or "HIGH-EDGE" in res["sniper_tier"]

    plan = res["progression_plan"]
    assert plan["base_unit_inr"] == 200.0
    assert len(plan["steps"]) == 3
    s1, s2, s3 = plan["steps"]
    assert s1["units"] == 1.0 and s1["stake_inr"] == 200.0
    assert s2["units"] == 2.15 and s2["stake_inr"] == 430.0
    assert s3["units"] == 4.60 and s3["stake_inr"] == 920.0
    assert plan["total_sequence_risk_inr"] == 1550.0  # 200 * 7.75
    # Honest mathematical multi-step sequence recovery (p1=0.65 -> 91.3% cumulative 3-step sequence recovery)
    assert plan["cumulative_sequence_win_rate_pct"] >= 90.0
    for step in plan["steps"]:
        assert step["net_profit_inr"] > 0


def test_process_control_and_new_api_routes(tmp_path: Path) -> None:
    clear_stop_sentinel()
    db_path = tmp_path / "ops_stage15.duckdb"
    pm = ParameterManager(db_path)
    assert pm.get("mlops", "gpu_mode") == "default"
    assert pm.get("operations", "target_website").startswith("https://yaarwin1.com")

    register_process("dummy_worker", 999_999, metadata={"role": "test"})
    st_proc = get_system_processes_status()
    assert "dummy_worker" in st_proc["processes"]
    unregister_process("dummy_worker", pid=999_999)

    # Seed DuckDB so /api/v1/forecast/live runs cleanly on real schema without upstream HTTP
    from database.connection import scoped_connection
    from database.repository import save_import_batch, save_records
    from database.schema import initialize_schema

    df = make_synthetic_history(n=220, seed=19, channel_id="wingo_30s")
    with scoped_connection(db_path) as conn:
        initialize_schema(conn)
        save_import_batch(
            conn,
            import_id="stage15_seed",
            filename="seed.csv",
            rows_total=len(df),
            rows_valid=len(df),
            rows_excluded=0,
            source_type="csv",
            channel_id="wingo_30s",
            payload_sha256="0" * 64,
        )
        save_records(conn, "stage15_seed", df, channel_id="wingo_30s")

    fetcher = WinGoDataFetcher(mode="yaarwin", yaarwin_type_id=30, db_path=db_path)
    fetcher._post_yaarwin_api = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("offline_test"))  # type: ignore[method-assign]
    app = create_app(db_path=db_path, fetcher=fetcher)
    client = TestClient(app)

    r_time = client.get("/api/v1/time")
    assert r_time.status_code == 200
    assert r_time.json()["timezone"] == IST_DISPLAY_LABEL
    assert r_time.json()["ist_now"].endswith("IST")

    trainer = ContinuousLiveTrainer(db_path=db_path)
    trainer._fetcher._post_yaarwin_api = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("offline_test"))  # type: ignore[method-assign]
    res_tr = trainer.train_and_forecast_once(gpu_mode="default", prefer_gpu=torch.cuda.is_available(), force_retrain=True)
    assert res_tr["status"] == "ready"

    r_fc = client.get("/api/v1/forecast/live")
    assert r_fc.status_code == 200
    assert len(r_fc.json()["forecast"]["predictions"]) == 5

    r_st = client.get("/api/v1/training/live/status")
    assert r_st.status_code == 200
    assert "trainer" in r_st.json()

    stop_res = stop_all_processes(terminate_self=False, kill_external_services=False)
    assert is_stop_sentinel_active() is True
    assert stop_res["action"] == "stop_all_processes"
    clear_stop_sentinel()


def test_scorecard_hit_miss_ledger_and_filtering(tmp_path: Path) -> None:
    from ml.scorecard import PredictionScorecardLedger

    ledger_file = tmp_path / "test_scorecard.json"
    ledger = PredictionScorecardLedger(storage_path=ledger_file)

    # 1. Register 3 out-of-sample forecasts
    ledger.record_forecast(
        "20261116100050001",
        {
            "predicted_size": "Big",
            "predicted_size_prob": 0.68,
            "predicted_color": "Green",
            "predicted_digit": 7,
            "top3_digits": [7, 5, 9],
            "reference_details": {"model_votes": [{"family_id": "torch_dnn", "call_size": "Big"}]},
        },
        sniper_opt={"is_sniper_active": True, "sniper_tier": "ULTRA SNIPER", "sniper_score": 88.0, "model_agreement_pct": 91.5},
    )
    ledger.record_forecast(
        "20261116100050002",
        {
            "predicted_size": "Small",
            "predicted_size_prob": 0.62,
            "predicted_color": "Red",
            "predicted_digit": 2,
            "top3_digits": [2, 4, 0],
            "reference_details": {"model_votes": [{"family_id": "xgb_gpu", "call_size": "Small"}]},
        },
        sniper_opt={"is_sniper_active": False, "sniper_tier": "STANDBY", "sniper_score": 60.0, "model_agreement_pct": 55.0},
    )
    ledger.record_forecast(
        "20261116100050003",
        {
            "predicted_size": "Big",
            "predicted_size_prob": 0.70,
            "predicted_color": "Green",
            "predicted_digit": 5,
            "top3_digits": [5, 7, 9],
            "reference_details": {"model_votes": []},
        },
        sniper_opt={"is_sniper_active": True, "sniper_tier": "ULTRA SNIPER", "sniper_score": 85.0, "model_agreement_pct": 87.5},
    )

    # 2. Settle records via DataFrame
    settle_df = pd.DataFrame([
        {"period": "20261116100050001", "number": 7, "big_small": "Big", "colors": "green"},       # Hit (Big, Green, #7 Exact)
        {"period": "20261116100050002", "number": 8, "big_small": "Big", "colors": "red"},         # Miss Size (predicted Small, actual Big), Color Hit (Red)
        {"period": "20261116100050003", "number": 5, "big_small": "Big", "colors": "green|violet"}, # Hit (Big, Green, #5 Exact)
    ])
    summary = ledger.audit_settled_records(settle_df)
    assert summary["total_audited"] == 3
    assert summary["size_accuracy_pct"] == round(2 / 3 * 100.0, 1)  # 66.7%
    assert summary["longest_win_streak"] >= 1
    assert summary["sniper_accuracy_pct"] == 100.0  # both sniper calls hit!

    # 3. Test filtering and cumulative PnL
    all_recs = ledger.get_audit_records(limit=10, filter_mode="all")
    assert len(all_recs) == 3
    # Check running PnL (+0.96 -> -1.00 -> +0.96 => +0.92)
    # Newest first:
    assert all_recs[0]["period"] == "20261116100050003"
    assert all_recs[0]["size_hit"] is True
    assert all_recs[0]["cumulative_pnl"] == 0.92

    sniper_recs = ledger.get_audit_records(limit=10, filter_mode="sniper")
    assert len(sniper_recs) == 2
    for r in sniper_recs:
        assert r["is_sniper_call"] is True

    misses = ledger.get_audit_records(limit=10, filter_mode="misses")
    assert len(misses) == 1
    assert misses[0]["period"] == "20261116100050002"
    assert misses[0]["color_hit"] is True  # Hedged color was hit!

