"""Unified 18-Family Model Catalog & Chronological Research Benchmark Runner."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from analytics.research_audit import (
    compute_conformal_prediction_sets,
    compute_extended_binary_metrics,
    compute_model_independence_analysis,
    detect_confidence_anomalies_and_leakage,
    evaluate_model_validation_gate,
    fit_and_apply_calibration,
)
from compute.gpu_manager import get_gpu_compute_manager
from ml.anomaly import build_anomaly_model
from ml.classical import build_classical_model
from ml.deep_models import build_deep_model
from ml.features import FEATURE_LABELS_HUMAN, build_causal_feature_matrix
from ml.markov_model import MultiParamMarkovModel
from services.system_monitor import record_inference_event


@dataclass(frozen=True)
class ModelFamilySpec:
    family_id: str
    display_name: str
    category: str  # "classical", "gpu_tree", "anomaly", "deep_cuda"
    supports_gpu: bool
    supports_sequence: bool
    is_unsupervised: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


MODEL_CATALOG: dict[str, ModelFamilySpec] = {
    "logistic_regression": ModelFamilySpec("logistic_regression", "Logistic Regression", "classical", False, False, False),
    "random_forest": ModelFamilySpec("random_forest", "Random Forest", "classical", False, False, False),
    "extra_trees": ModelFamilySpec("extra_trees", "Extra Trees", "classical", False, False, False),
    "svm": ModelFamilySpec("svm", "SVM", "classical", False, False, False),
    "knn": ModelFamilySpec("knn", "KNN", "classical", False, False, False),
    "decision_tree": ModelFamilySpec("decision_tree", "Decision Tree", "classical", False, False, False),
    "gradient_boosting": ModelFamilySpec("gradient_boosting", "Gradient Boosting", "classical", False, False, False),
    "hist_gradient_boosting": ModelFamilySpec("hist_gradient_boosting", "HistGradientBoosting", "classical", False, False, False),
    "xgboost": ModelFamilySpec("xgboost", "XGBoost", "gpu_tree", True, False, False),
    "lightgbm": ModelFamilySpec("lightgbm", "LightGBM", "classical", False, False, False),
    "catboost": ModelFamilySpec("catboost", "CatBoost", "gpu_tree", True, False, False),
    "isolation_forest": ModelFamilySpec("isolation_forest", "Isolation Forest", "anomaly", False, False, True),
    "one_class_svm": ModelFamilySpec("one_class_svm", "One-Class SVM", "anomaly", False, False, True),
    "deep_resnet": ModelFamilySpec("deep_resnet", "Deep ResNet (PyTorch)", "deep_cuda", True, False, False),
    "deep_tcn": ModelFamilySpec("deep_tcn", "TCN Sequence Net", "deep_cuda", True, True, False),
    "deep_transformer": ModelFamilySpec("deep_transformer", "RoPE Transformer", "deep_cuda", True, True, False),
    "deep_bilstm_attn": ModelFamilySpec("deep_bilstm_attn", "BiLSTM Attention (PyTorch)", "deep_cuda", True, True, False),
    "deep_mlp_mixer": ModelFamilySpec("deep_mlp_mixer", "MLP-Mixer TabNet (PyTorch)", "deep_cuda", True, False, False),
    "deep_multitask_digit": ModelFamilySpec("deep_multitask_digit", "Multi-Task Hybrid (BS+10D)", "deep_cuda", True, True, False),
    "deep_tfgated": ModelFamilySpec("deep_tfgated", "Temporal Fusion Gated (PyTorch)", "deep_cuda", True, True, False),
    "deep_kan": ModelFamilySpec("deep_kan", "Kolmogorov-Arnold Network (PyTorch)", "deep_cuda", True, True, False),
    "deep_autoencoder": ModelFamilySpec("deep_autoencoder", "Autoencoder", "deep_cuda", True, False, True),
    "deep_vae": ModelFamilySpec("deep_vae", "VAE", "deep_cuda", True, False, True),
    "markov_multi_param": ModelFamilySpec("markov_multi_param", "Multi-Param Markov Chain", "markov", False, True, False),
}

FAST_CORE_FAMILIES: tuple[str, ...] = (
    "markov_multi_param",
    "logistic_regression",
    "random_forest",
    "extra_trees",
    "hist_gradient_boosting",
    "xgboost",
    "lightgbm",
    "catboost",
    "deep_resnet",
    "deep_tcn",
    "deep_bilstm_attn",
)


def list_model_families() -> list[dict[str, Any]]:
    return [spec.to_dict() for spec in MODEL_CATALOG.values()]


def build_model_by_family(
    family_id: str,
    *,
    hyperparams: Optional[dict[str, Any]] = None,
    prefer_gpu: bool = True,
    random_state: int = 42,
) -> Any:
    """Create any of the 22 registered model families using one uniform entrypoint."""
    fid = family_id.lower().strip()
    if fid not in MODEL_CATALOG:
        raise KeyError(f"Unsupported model family '{family_id}'. Registered: {list(MODEL_CATALOG)}")
    spec = MODEL_CATALOG[fid]
    hp = dict(hyperparams or {})
    if spec.category == "markov":
        return MultiParamMarkovModel(
            max_order=int(hp.get("max_order", 5)),
            alpha=float(hp.get("alpha", 1.25)),
            decay_halflife=int(hp.get("decay_halflife", 600)),
            temperature=float(hp.get("temperature", 1.0)),
            random_state=random_state,
        )
    if spec.category in {"classical", "gpu_tree"}:
        return build_classical_model(fid, hyperparams=hp, prefer_gpu=prefer_gpu, random_state=random_state)
    if spec.category == "anomaly":
        return build_anomaly_model(fid, hyperparams=hp, random_state=random_state)
    return build_deep_model(fid, hyperparams=hp, prefer_gpu=prefer_gpu, random_state=random_state)


def compute_permutation_drivers(
    model: Any,
    X_eval: pd.DataFrame,
    y_eval: np.ndarray,
    *,
    X_seq: Optional[np.ndarray] = None,
    top_k: int = 8,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Compute local OOS permutation importance for explainability."""
    if len(X_eval) < 10:
        return []
    rng = np.random.default_rng(seed)
    X_arr = X_eval.to_numpy(dtype=np.float32)

    def _eval_probs(xa: np.ndarray) -> np.ndarray:
        if X_seq is not None:
            try:
                return model.predict_proba(xa, X_seq=X_seq)[:, 1]
            except TypeError:
                pass
        return model.predict_proba(xa)[:, 1]

    base_probs = _eval_probs(X_arr)
    base_acc = float(np.mean((base_probs >= 0.5).astype(int) == y_eval))
    cols = list(X_eval.columns)
    scores: list[tuple[str, float]] = []
    # Evaluate up to 24 informative features to preserve tight latency budgets
    for c_idx in range(min(len(cols), 24)):
        X_perm = X_arr.copy()
        rng.shuffle(X_perm[:, c_idx])
        p_probs = _eval_probs(X_perm)
        p_acc = float(np.mean((p_probs >= 0.5).astype(int) == y_eval))
        scores.append((cols[c_idx], round(max(0.0, base_acc - p_acc), 5)))
    scores.sort(key=lambda kv: kv[1], reverse=True)
    return [
        {
            "feature": col,
            "label": FEATURE_LABELS_HUMAN.get(col, col),
            "importance_drop": float(val),
        }
        for col, val in scores[:top_k]
    ]


def run_unified_model_benchmark(
    df: pd.DataFrame,
    *,
    families: Optional[list[str]] = None,
    train_fraction: float = 0.70,
    purge_gap: int = 5,
    calibration_method: str = "temperature",
    prefer_gpu: bool = True,
    hyperparams_by_family: Optional[dict[str, dict[str, Any]]] = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Execute purged chronological holdout evaluation across selected or all 18 model families.

    Includes:
    - Strict prior-to-t causal features + purge gap between train, calibration, and holdout slices.
    - Individual model metrics, calibrated probabilities, validation gate, and conformal coverage.
    - Soft-voting, hard-voting, confidence-weighted, stacked meta-learner, and Coin-Flip Null baselines.
    - Pairwise correlation & effective independent model count ``N_eff``.
    - Honest execution device reporting per model family.
    """
    t0 = time.perf_counter()
    X, y_bs, _y_dig, _y_col, periods = build_causal_feature_matrix(df)
    n_rows = len(X)
    if n_rows < 60:
        return {
            "status": "insufficient_data",
            "n_rows": n_rows,
            "message": f"Need at least 60 post-warmup contiguous records (got {n_rows}).",
        }

    seq_win = X.attrs.get("seq_windows")
    selected = list(families) if families else list(MODEL_CATALOG.keys())
    selected = [f for f in selected if f in MODEL_CATALOG]
    if not selected:
        raise ValueError("No valid model families selected.")

    gap = max(1, int(purge_gap))
    min_required = 52 + 2 * gap
    if n_rows < min_required:
        return {
            "status": "insufficient_data",
            "n_rows": n_rows,
            "message": f"Need at least {min_required} post-warmup records to honor purge_gap={gap} (got {n_rows}).",
        }
    train_end = max(30, min(n_rows - (gap * 2 + 22), int(n_rows * train_fraction)))
    cal_start = train_end + gap
    avail_tail = n_rows - cal_start - gap
    cal_end = min(n_rows - gap - 10, cal_start + max(12, avail_tail // 2))
    eval_start = cal_end + gap

    X_np = X.to_numpy(dtype=np.float32)
    y_np = y_bs.to_numpy(dtype=np.int64)
    X_train, y_train = X_np[:train_end], y_np[:train_end]
    X_cal, y_cal = X_np[cal_start:cal_end], y_np[cal_start:cal_end]
    X_eval, y_eval = X_np[eval_start:], y_np[eval_start:]
    S_train = seq_win[:train_end] if seq_win is not None else None
    S_cal = seq_win[cal_start:cal_end] if seq_win is not None else None
    S_eval = seq_win[eval_start:] if seq_win is not None else None

    if len(np.unique(y_train)) < 2 or len(X_eval) < 10:
        return {
            "status": "insufficient_class_variance",
            "n_rows": n_rows,
            "message": "Training or holdout slice lacks both Big and Small classes.",
        }

    gpu_mgr = get_gpu_compute_manager()
    rec_bs = gpu_mgr.recommend_batch_size(sample_count=len(X_train))
    eval_results: list[dict[str, Any]] = []
    cal_probs_by_model: dict[str, np.ndarray] = {}
    eval_probs_by_model: dict[str, np.ndarray] = {}
    eval_raw_by_model: dict[str, np.ndarray] = {}
    fitted_models: dict[str, Any] = {}
    gpu_used_any = False

    for idx_f, fid in enumerate(selected):
        spec = MODEL_CATALOG[fid]
        hp = dict((hyperparams_by_family or {}).get(fid, {}))
        hp.setdefault("batch_size", rec_bs)
        est = build_model_by_family(fid, hyperparams=hp, prefer_gpu=prefer_gpu, random_state=random_state + idx_f)
        m_t0 = time.perf_counter()
        if spec.supports_sequence and S_train is not None and hasattr(est, "fit"):
            try:
                est.fit(X_train, y_train, X_seq=S_train)
            except TypeError:
                est.fit(X_train, y_train)
        else:
            est.fit(X_train, y_train)
        train_ms = round((time.perf_counter() - m_t0) * 1000.0, 2)

        def _pred_p(xm: np.ndarray, sm: Optional[np.ndarray], _spec: Any = spec, _est: Any = est) -> np.ndarray:
            if _spec.supports_sequence and sm is not None:
                try:
                    return _est.predict_proba(xm, X_seq=sm)[:, 1]
                except TypeError:
                    pass
            return _est.predict_proba(xm)[:, 1]

        p_cal_raw = _pred_p(X_cal, S_cal) if len(X_cal) >= 10 else np.full(len(X_cal), 0.5)
        p_eval_raw = _pred_p(X_eval, S_eval)
        if len(X_cal) >= 15 and len(np.unique(y_cal)) >= 2:
            p_eval_cal, cal_info = fit_and_apply_calibration(y_cal, p_cal_raw, p_eval_raw, method=calibration_method)
        else:
            p_eval_cal, cal_info = p_eval_raw, {"method": "none"}

        metrics = compute_extended_binary_metrics(y_eval, p_eval_cal, train_n=len(X_train), eval_n=len(X_eval))
        # Align calibration vs evaluation probability scale for finite-sample conformal guarantees
        conformal = compute_conformal_prediction_sets(y_cal, p_cal_raw, p_eval_raw)
        gate_status, gate_reason = evaluate_model_validation_gate(metrics)
        dev_exec = str(getattr(est, "device_executed", "cpu"))
        if "cuda" in dev_exec.lower():
            gpu_used_any = True

        cal_probs_by_model[spec.display_name] = p_cal_raw
        eval_probs_by_model[spec.display_name] = p_eval_cal
        eval_raw_by_model[spec.display_name] = p_eval_raw
        fitted_models[fid] = est
        eval_results.append(
            {
                "family_id": fid,
                "model_name": spec.display_name,
                "category": spec.category,
                "executed_device": dev_exec,
                "fallback_reason": getattr(est, "fallback_reason", None),
                "parameter_count": int(getattr(est, "parameter_count", 0)),
                "train_ms": train_ms,
                "calibration": cal_info,
                "conformal": conformal,
                "validation_status": gate_status,
                "validation_reason": gate_reason,
                **metrics,
            }
        )

    # Ensemble Strategies vs Coin-Flip Null (0.5)
    ensembles: dict[str, dict[str, Any]] = {}
    if eval_probs_by_model:
        mat_eval = np.column_stack(list(eval_probs_by_model.values()))
        mat_eval_raw = np.column_stack(list(eval_raw_by_model.values()))
        p_soft = np.mean(mat_eval, axis=1)
        votes = np.mean((mat_eval >= 0.5).astype(float), axis=1)
        p_hard = np.clip(votes, 0.05, 0.95)
        ensembles["Soft Voting Ensemble"] = compute_extended_binary_metrics(y_eval, p_soft, train_n=len(X_train), eval_n=len(X_eval))
        ensembles["Majority Hard Voting"] = compute_extended_binary_metrics(y_eval, p_hard, train_n=len(X_train), eval_n=len(X_eval))

        # LogLoss inverse weighted & stacked ensembles use matching raw scale across cal and eval slices
        mat_cal = np.column_stack(list(cal_probs_by_model.values()))
        if len(X_cal) >= 12 and len(np.unique(y_cal)) >= 2:
            losses = [float(np.mean((y_cal - np.clip(c, 1e-4, 1 - 1e-4)) ** 2)) for c in mat_cal.T]
            inv_w = np.array([1.0 / max(1e-4, loss_val) for loss_val in losses], dtype=float)
            inv_w /= inv_w.sum()
            p_weighted = mat_eval_raw @ inv_w
            ensembles["Inverse-Brier Weighted"] = compute_extended_binary_metrics(y_eval, p_weighted, train_n=len(X_train), eval_n=len(X_eval))

            meta = LogisticRegression(C=0.5, max_iter=300)
            meta.fit(mat_cal, y_cal)
            p_stacked = meta.predict_proba(mat_eval_raw)[:, 1]
            ensembles["Stacked Meta-Learner"] = compute_extended_binary_metrics(y_eval, p_stacked, train_n=len(X_train), eval_n=len(X_eval))

        p_null = np.full(len(y_eval), 0.5, dtype=float)
        ensembles["Random Walk Null (p=0.50)"] = compute_extended_binary_metrics(y_eval, p_null, train_n=len(X_train), eval_n=len(X_eval))

    independence = compute_model_independence_analysis(eval_probs_by_model)
    anomalies = detect_confidence_anomalies_and_leakage(
        {r["model_name"]: r for r in eval_results},
        feature_names=list(X.columns),
    )

    best_supervised = min(
        (r for r in eval_results if MODEL_CATALOG[r["family_id"]].is_unsupervised is False),
        key=lambda r: r["brier"],
        default=eval_results[0],
    )
    best_spec = MODEL_CATALOG[best_supervised["family_id"]]
    top_drivers = compute_permutation_drivers(
        fitted_models[best_supervised["family_id"]],
        X.iloc[eval_start:],
        y_eval,
        X_seq=S_eval if best_spec.supports_sequence else None,
    )

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    record_inference_event(
        stage="unified_22_benchmark",
        model_count=len(eval_results),
        latency_ms=total_ms,
        gpu_used=gpu_used_any,
        device="cuda:0" if gpu_used_any else "cpu",
        total_params=sum(r["parameter_count"] for r in eval_results),
    )

    return {
        "status": "completed",
        "disclaimer": (
            "Retrospective chronological out-of-sample research benchmark. "
            "No forward gambling predictions or wagering signals are produced."
        ),
        "n_total_records": int(len(df)),
        "n_post_warmup": n_rows,
        "train_n": int(len(X_train)),
        "cal_n": int(len(X_cal)),
        "eval_n": int(len(X_eval)),
        "purge_gap": int(purge_gap),
        "split_start_period": str(periods.iloc[eval_start]),
        "split_end_period": str(periods.iloc[-1]),
        "calibration_method": calibration_method,
        "duration_ms": total_ms,
        "gpu_used_any": gpu_used_any,
        "gpu_snapshot": gpu_mgr.get_hardware_snapshot().to_dict(),
        "models": eval_results,
        "ensembles": ensembles,
        "independence": independence,
        "anomalies": anomalies,
        "top_feature_drivers": top_drivers,
        "best_model": best_supervised["model_name"],
        "fitted_models": fitted_models,
    }
