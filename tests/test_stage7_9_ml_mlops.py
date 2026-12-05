"""Stage 7 & 9 tests: GPU Compute Manager, All 18 Model Families, Calibration, HPO, MLOps Lifecycle."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd

from analytics.ml_deep_analyzer import run_deep_ml_evaluation_analysis
from analytics.predictive_benchmark import walk_forward_backtest
from analytics.research_audit import (
    compute_conformal_prediction_sets,
    fit_and_apply_calibration,
)
from compute.gpu_manager import GPUComputeManager
from core.ingest import make_synthetic_history, normalize_records
from core.validation import validate_records
from ml.features import build_causal_feature_matrix
from ml.registry_models import FAST_CORE_FAMILIES, MODEL_CATALOG, build_model_by_family, run_unified_model_benchmark
from mlops.champion_challenger import ChampionChallengerManager
from mlops.drift_monitor import DriftMonitor
from mlops.evaluation_ledger import EvaluationLedger
from mlops.experiments import ExperimentManager
from mlops.registry import ModelRegistry
from mlops.shadow_mode import ShadowEvaluator


def _synthetic_clean_df(n: int = 160) -> pd.DataFrame:
    raw = make_synthetic_history(n=n, seed=123, channel_id="synthetic_rng")
    norm, _ = normalize_records(raw)
    clean, _, _ = validate_records(norm)
    return clean


class TestGPUComputeManager:
    def test_probe_and_priority_job_lifecycle(self) -> None:
        mgr = GPUComputeManager()
        snap = mgr.get_hardware_snapshot(run_library_smoke=False)
        assert snap.device_name
        import torch

        has_cuda = bool(torch.cuda.is_available())
        assert snap.cuda_available is has_cuda

        bs = mgr.recommend_batch_size(sample_count=512, estimated_param_count=2_000_000)
        assert 8 <= bs <= 128

        dev_lgb, _, reason_lgb = mgr.resolve_execution_device(prefer_gpu=True, model_family="lightgbm")
        assert dev_lgb == "cpu"
        assert ("CPU-only" in (reason_lgb or "")) or ("unavailable" in (reason_lgb or ""))

        dev_torch, amp_ok, _ = mgr.resolve_execution_device(prefer_gpu=True, model_family="torch")
        if has_cuda:
            assert dev_torch == "cuda:0" and amp_ok is True
        else:
            assert dev_torch == "cpu" and amp_ok is False

        def _fast_task(job, guard):
            guard()
            return {"ok": True, "executed_device": job.executed_device}

        rec = mgr.submit_job("smoke_eval", _fast_task, job_type="evaluation", prefer_gpu=False)
        deadline = time.time() + 4.0
        while time.time() < deadline:
            cur = mgr.get_job(rec.job_id)
            if cur and cur["state"] == "COMPLETED":
                break
            time.sleep(0.05)
        cur = mgr.get_job(rec.job_id)
        assert cur is not None and cur["state"] == "COMPLETED"
        assert cur["executed_device"] == "cpu"

        # Pause and cancel queued job
        def _slow_task(job, guard):
            for _ in range(10):
                guard()
                time.sleep(0.05)
            return {}

        rec2 = mgr.submit_job("pausable", _slow_task, job_type="hpo", prefer_gpu=False)
        mgr.pause_job(rec2.job_id)
        mgr.cancel_job(rec2.job_id)
        mgr.shutdown()


class TestAll22ModelFamilies:
    def test_all_22_families_registered_and_independently_runnable(self, tmp_path: Path) -> None:
        assert len(MODEL_CATALOG) >= 22
        assert "deep_tfgated" in MODEL_CATALOG
        assert "deep_kan" in MODEL_CATALOG
        df = _synthetic_clean_df(140)
        X, y_bs, _, _, _ = build_causal_feature_matrix(df)
        seq_win = X.attrs.get("seq_windows")
        X_np = X.to_numpy(dtype=np.float32)
        y_np = y_bs.to_numpy(dtype=np.int64)
        split = len(X_np) - 25

        executed_devices: dict[str, str] = {}
        for idx, fid in enumerate(MODEL_CATALOG):
            est = build_model_by_family(
                fid,
                hyperparams={"epochs": 2, "iterations": 12, "n_estimators": 16, "max_iter": 16},
                prefer_gpu=True,
                random_state=42 + idx,
            )
            if MODEL_CATALOG[fid].supports_sequence and seq_win is not None:
                est.fit(X_np[:split], y_np[:split], X_seq=seq_win[:split])
                probs = est.predict_proba(X_np[split:], X_seq=seq_win[split:])
            else:
                est.fit(X_np[:split], y_np[:split])
                probs = est.predict_proba(X_np[split:])

            assert probs.shape == (len(X_np) - split, 2)
            assert np.all((probs >= 0.0) & (probs <= 1.0))
            assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)
            executed_devices[fid] = str(getattr(est, "device_executed", "cpu"))

            # Verify checkpoint serialization on representative models
            if fid in {"logistic_regression", "deep_resnet"}:
                ckpt = est.save_checkpoint(tmp_path / f"{fid}.ckpt")
                assert ckpt.exists()

        # Verify CUDA ran on GPU-capable PyTorch / XGBoost / CatBoost when CUDA is present, else clean CPU fallback
        import torch

        expected_gpu_dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        assert executed_devices["deep_resnet"] == expected_gpu_dev
        assert executed_devices["xgboost"] == expected_gpu_dev
        assert executed_devices["catboost"] == expected_gpu_dev
        assert executed_devices["lightgbm"] == "cpu"

    def test_cpu_fallback_mode_on_deep_model(self) -> None:
        df = _synthetic_clean_df(110)
        X, y_bs, _, _, _ = build_causal_feature_matrix(df)
        est = build_model_by_family("deep_resnet", hyperparams={"epochs": 2}, prefer_gpu=False)
        est.fit(X.to_numpy(dtype=np.float32), y_bs.to_numpy(dtype=np.int64))
        assert est.device_executed == "cpu"


class TestCalibrationIndependenceAndMLOps:
    def test_unified_benchmark_calibration_neff_and_mlops_ledger(self, tmp_path: Path) -> None:
        dbp = tmp_path / "mlops_test.duckdb"
        df = _synthetic_clean_df(200)
        bench = run_unified_model_benchmark(
            df,
            families=list(FAST_CORE_FAMILIES[:4]) + ["deep_resnet"],
            calibration_method="isotonic",
            prefer_gpu=True,
        )
        assert bench["status"] == "completed"
        assert "Soft Voting Ensemble" in bench["ensembles"]
        assert "Stacked Meta-Learner" in bench["ensembles"]
        assert "Random Walk Null (p=0.50)" in bench["ensembles"]
        assert bench["independence"]["n_eff"] >= 1.0

        # Calibration & conformal diagnostics
        rng = np.random.default_rng(7)
        cal_y = rng.integers(0, 2, size=60)
        cal_p = rng.uniform(0.1, 0.9, size=60)
        eval_p = rng.uniform(0.1, 0.9, size=40)
        for m in ("temperature", "platt", "isotonic"):
            cal_out, info = fit_and_apply_calibration(cal_y, cal_p, eval_p, method=m)
            assert cal_out.shape == (40,) and info["method"] == m
        conf = compute_conformal_prediction_sets(cal_y, cal_p, eval_p, alpha=0.10)
        assert 0.0 <= conf["abstention_rate"] <= 1.0

        # Model Registry + Champion/Challenger + Rollback
        reg = ModelRegistry(dbp)
        m1 = reg.register_model(
            family="logistic_regression",
            architecture="Linear",
            version="3.0.0",
            dataset_hash="abc123",
            hyperparameters={"C": 1.0},
            training_window_start="SYNTH001",
            training_window_end="SYNTH120",
            device_executed="cpu",
            metrics={"accuracy": 0.52, "brier": 0.252, "ece": 0.04, "n": 40, "validation_status": "PASSED"},
            is_champion=True,
            stage="champion",
        )
        m2 = reg.register_model(
            family="logistic_regression",
            architecture="Linear",
            version="3.0.1",
            dataset_hash="abc123",
            hyperparameters={"C": 0.25},
            training_window_start="SYNTH001",
            training_window_end="SYNTH120",
            device_executed="cpu",
            metrics={"accuracy": 0.55, "brier": 0.244, "ece": 0.03, "n": 40, "validation_status": "PASSED"},
        )
        ccm = ChampionChallengerManager(reg)
        verdict = ccm.promote_if_eligible(
            challenger_model_id=m2["model_id"],
            challenger_metrics=m2["metrics"],
            family="logistic_regression",
        )
        assert verdict["promote"] is True
        assert reg.get_champion("logistic_regression")["model_id"] == m2["model_id"]

        rb = ccm.rollback(m1["model_id"])
        assert rb["rolled_back"] is True
        assert reg.get_champion("logistic_regression")["model_id"] == m1["model_id"]

        # Evaluation Ledger persistence
        ledger = EvaluationLedger(dbp)
        eids = ledger.record_benchmark_results(bench, dataset_hash="abc123", channel_id="synthetic_rng")
        assert len(eids) == len(bench["models"])
        ev_df = ledger.list_evaluations(channel_id="synthetic_rng")
        assert len(ev_df) == len(bench["models"])

        # HPO Experiment Manager (Optuna + Grid)
        exp_mgr = ExperimentManager(dbp)
        hpo_opt = exp_mgr.run_hpo_study(df, model_family="logistic_regression", search_method="optuna", max_trials=2)
        hpo_grid = exp_mgr.run_hpo_study(df, model_family="logistic_regression", search_method="grid", max_trials=2)
        assert hpo_opt["trials_run"] == 2 and hpo_grid["trials_run"] == 2
        assert len(exp_mgr.list_experiments()) == 4

        # Shadow mode + Drift monitor
        est_a = build_model_by_family("logistic_regression", hyperparams={"C": 1.0})
        est_b = build_model_by_family("logistic_regression", hyperparams={"C": 0.1})
        X_np = build_causal_feature_matrix(df)[0].to_numpy(dtype=np.float32)
        y_np = build_causal_feature_matrix(df)[1].to_numpy(dtype=np.int64)
        est_a.fit(X_np, y_np)
        est_b.fit(X_np, y_np)
        shadow = ShadowEvaluator().evaluate_shadow_pair(df, champion_model=est_a, shadow_model=est_b)
        assert shadow["status"] == "completed" and "mean_prob_disagreement" in shadow

        dm = DriftMonitor(psi_threshold=0.10, retrain_cooldown_seconds=60.0)
        shifted = df.copy()
        shifted["number"] = 9  # extreme distributional shift to trigger drift + retrain
        drift_res = dm.assess_dataframe_drift(df, shifted)
        assert drift_res["drift_detected"] is True
        assert drift_res["trigger_retrain"] is True
        drift_res2 = dm.assess_dataframe_drift(df, shifted)
        assert drift_res2["trigger_retrain"] is False  # cooldown prevents thrashing

    def test_retrospective_wrappers_and_cli(self, tmp_path: Path) -> None:
        from run_ml_analysis import main as ml_main

        df = _synthetic_clean_df(140)
        wf = walk_forward_backtest(df, test_rounds=30, min_train_rounds=50)
        assert wf is not None and wf["mode"] == "retrospective_walk_forward"

        deep = run_deep_ml_evaluation_analysis(df, scale_tier="fast", families=["logistic_regression", "random_forest"])
        assert deep["status"] == "completed"

        rc = ml_main(["--source", "synthetic", "--tier", "fast", "--out-dir", str(tmp_path / "ml_out")])
        assert rc == 0
        assert any((tmp_path / "ml_out").glob("*.md"))
        assert any((tmp_path / "ml_out").glob("*.json"))
