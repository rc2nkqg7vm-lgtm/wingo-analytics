"""Phase 3 TDD regression tests for feature safety, ML honesty, vectorization, GPU queue, and MCP probing."""

from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest


def test_features_temporal_and_hmm_handle_all_nan_and_invalid_inputs() -> None:
    from analytics.regime_hmm import WinGoRegimeHMM
    from analytics.temporal import cusum_analysis, rolling_entropy
    from ml.features import build_causal_feature_matrix

    all_nan = pd.DataFrame(
        {
            "period": ["P1", "P2", "P3"],
            "number": [None, float("nan"), None],
            "big_small": [None, None, None],
        }
    )
    X, yb, yd, ps, cs = build_causal_feature_matrix(all_nan)
    assert X.empty and yb.empty and yd.empty

    bad_df = pd.DataFrame({"period": ["P1", "P2"], "number": [-5, "not_a_digit"]})
    assert rolling_entropy(bad_df, window=2).empty
    assert cusum_analysis(bad_df).empty

    hmm = WinGoRegimeHMM().fit(["Big", None, "7", "bad", 2, float("nan"), 8, 1, 9, 0, 6, 3])
    res = hmm.decode_regime(["Big", 7, 6])
    assert res["active_regime"] in {"MOMENTUM", "ALTERNATION", "DIFFUSION"}


@pytest.mark.benchmark
def test_entropy_auditor_approximate_entropy_is_fast_and_accurate() -> None:
    from analytics.prng_cipher import EntropyAuditor

    cyclic = [1, 2, 1, 2] * 250  # N = 1,000
    t0 = time.perf_counter()
    apen = EntropyAuditor.approximate_entropy(cyclic, m=2, r=0.2)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert 0.0 <= apen < 0.15
    assert elapsed_ms < 250.0


def test_model_registries_and_parameters_view_cover_all_24_catalog_families() -> None:
    from analytics.research_audit import MODEL_METADATA_REGISTRY
    from dashboard.parameters_view import MODEL_PARAMETER_REGISTRY
    from ml.registry_models import MODEL_CATALOG

    assert len(MODEL_CATALOG) == 24
    # Every MODEL_CATALOG display_name must have metadata
    for fid, spec in MODEL_CATALOG.items():
        assert spec.display_name in MODEL_METADATA_REGISTRY, f"Missing metadata for {fid} ({spec.display_name})"

    param_by_id = {m["id"]: m for m in MODEL_PARAMETER_REGISTRY}
    assert "isolation_forest" in param_by_id
    lgb = param_by_id.get("lightgbm_gpu") or param_by_id.get("lightgbm")
    assert lgb is not None
    assert "CUDA" not in str(lgb["device"])


def test_live_predictor_deterministic_unfitted_votes_and_mcp_truthful_probe(tmp_path: Path) -> None:
    from core.ingest import make_synthetic_history, normalize_records
    from core.validation import validate_records
    from ml.live_predictor import LivePredictionEngine
    from services.mcp_hub import MultiMCPHub

    raw = make_synthetic_history(120, seed=55, channel_id="synthetic_rng")
    norm, _ = normalize_records(raw)
    clean, _, _ = validate_records(norm)

    eng = LivePredictionEngine(gpu_mode="default", prefer_gpu=False)
    fit_res = eng.fit_fast_preview(clean)
    assert fit_res["status"] == "completed"
    pred = eng.predict_next_5(clean)
    votes = pred["next_1"]["reference_details"]["model_votes"]
    assert len(votes) == 24
    unfitted = [v for v in votes if not v.get("is_fitted", True)]
    assert unfitted, "Expected unfitted models in default mode to be explicitly tagged is_fitted=False"
    # Deterministic baseline across processes (no randomized hash(fid) jitter)
    probs_unfitted = {v["prob_big"] for v in unfitted}
    assert len(probs_unfitted) == 1

    hub = MultiMCPHub()
    with patch("compute.gpu_manager.probe_gpu_capabilities") as mock_probe:
        mock_probe.return_value = type(
            "Snap",
            (),
            {"cuda_available": False, "device_name": "cpu", "vram_total_mb": 0.0, "torch_version": "2.14.1"},
        )()
        matrix = hub.get_system_health_matrix(force_refresh=True)
    nv = matrix["mcps"]["nvidia-app"]
    assert nv["status"] == "CPU_ONLY"
    assert "621.14" not in str(nv)


def test_mlops_registry_archives_old_champion_on_register(tmp_path: Path) -> None:
    from mlops.registry import ModelRegistry

    reg = ModelRegistry(tmp_path / "reg.duckdb")
    reg.register_model(
        family="random_forest",
        architecture="RF-1",
        version="1.0",
        dataset_hash="abc",
        hyperparameters={},
        training_window_start="2026-12-01",
        training_window_end="2026-12-02",
        device_executed="cpu",
        metrics={"brier": 0.25},
        stage="champion",
        is_champion=True,
    )
    reg.register_model(
        family="random_forest",
        architecture="RF-2",
        version="2.0",
        dataset_hash="def",
        hyperparameters={},
        training_window_start="2026-12-02",
        training_window_end="2026-12-03",
        device_executed="cpu",
        metrics={"brier": 0.24},
        stage="champion",
        is_champion=True,
    )
    rows = reg.list_models(family="random_forest", limit=10)
    champs = [r for r in rows if r["is_champion"] or r["stage"] == "champion"]
    assert len(champs) == 1
    assert champs[0]["version"] == "2.0"


def test_live_predictor_empty_binary_models_falls_back_to_markov_without_zero_collapse(tmp_path: Path) -> None:
    from core.ingest import make_synthetic_history, normalize_records
    from core.validation import validate_records
    from ml.live_predictor import LivePredictionEngine

    raw = make_synthetic_history(120, seed=55, channel_id="synthetic_rng")
    norm, _ = normalize_records(raw, default_channel_id="synthetic_rng")
    clean, _, _ = validate_records(norm)
    eng = LivePredictionEngine(prefer_gpu=False)
    # Explicitly ensure binary_models and model_weights are empty (cold engine prior to fit_fast_preview)
    eng.binary_models = {}
    eng.model_weights = {}
    res = eng.predict_multi_horizon(clean, steps=1)
    n1 = res["next_1"]
    assert 0.40 <= float(n1["predicted_size_prob"]) <= 0.65
    assert "predicted_size" in n1 and "predicted_color" in n1
