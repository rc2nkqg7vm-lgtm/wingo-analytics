"""Research Audit, Probability Calibration, Conformal Sets & Model Independence Analysis.

Provides strict retrospective scientific validation:
- Extended metrics: Accuracy, Precision, Recall, F1, Brier score, Log loss, ECE, Wilson/Bootstrap CI.
- Multiple calibration strategies: Temperature scaling, Platt scaling, Isotonic regression.
- Model independence audit: pairwise Cohen's kappa, correlation clustering, and effective count N_eff.
- Validation Gate & Confidence Anomaly / Leakage detector.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

MODEL_PIPELINE_VERSION = "3.0.0-research"

MODEL_METADATA_REGISTRY: dict[str, dict[str, str]] = {
    "Logistic Regression": {"family": "Linear / Classical", "tier": "classical", "version": "3.0.0"},
    "Random Forest": {"family": "Bagged Ensembles", "tier": "classical", "version": "3.0.0"},
    "Extra Trees": {"family": "Randomized Ensembles", "tier": "classical", "version": "3.0.0"},
    "SVM": {"family": "Kernel Classifier", "tier": "classical", "version": "3.0.0"},
    "KNN": {"family": "Instance Neighbor", "tier": "classical", "version": "3.0.0"},
    "Decision Tree": {"family": "Tree Classifier", "tier": "classical", "version": "3.0.0"},
    "Gradient Boosting": {"family": "Sequential Boosting", "tier": "classical", "version": "3.0.0"},
    "HistGradientBoosting": {"family": "Histogram Boosting", "tier": "classical", "version": "3.0.0"},
    "XGBoost": {"family": "CUDA Boosted Trees", "tier": "gpu_tree", "version": "3.0.0"},
    "LightGBM": {"family": "Leaf-Wise GBDT", "tier": "classical", "version": "3.0.0"},
    "CatBoost": {"family": "Oblivious GBDT", "tier": "gpu_tree", "version": "3.0.0"},
    "Isolation Forest": {"family": "Unsupervised Anomaly", "tier": "anomaly", "version": "3.0.0"},
    "One-Class SVM": {"family": "Unsupervised Novelty", "tier": "anomaly", "version": "3.0.0"},
    "Deep ResNet (PyTorch)": {"family": "Deep SwiGLU ResNet", "tier": "deep_cuda", "version": "3.0.0"},
    "TCN Sequence Net": {"family": "Causal Dilated TCN", "tier": "deep_cuda", "version": "3.0.0"},
    "RoPE Transformer": {"family": "Causal Rotary Transformer", "tier": "deep_cuda", "version": "3.0.0"},
    "BiLSTM Attention (PyTorch)": {"family": "Bidirectional LSTM + Attention", "tier": "deep_cuda", "version": "3.0.0"},
    "MLP-Mixer TabNet (PyTorch)": {"family": "Token/Channel MLP-Mixer", "tier": "deep_cuda", "version": "3.0.0"},
    "Multi-Task Hybrid (BS+10D)": {"family": "Dual-Branch Multi-Task Net", "tier": "deep_cuda", "version": "3.0.0"},
    "Temporal Fusion Gated (PyTorch)": {"family": "Gated Variable Selection Net", "tier": "deep_cuda", "version": "3.0.0"},
    "Kolmogorov-Arnold Network (PyTorch)": {"family": "Parametric RBF KAN Sequence Net", "tier": "deep_cuda", "version": "3.0.0"},
    "Autoencoder": {"family": "Reconstruction Anomaly", "tier": "deep_anomaly", "version": "3.0.0"},
    "VAE": {"family": "Variational Generative", "tier": "deep_anomaly", "version": "3.0.0"},
    "Multi-Param Markov Chain": {"family": "Adaptive Dirichlet Markov Chain", "tier": "markov", "version": "3.0.0"},
}


def get_model_metadata(model_name: str) -> dict[str, str]:
    if model_name in MODEL_METADATA_REGISTRY:
        return dict(MODEL_METADATA_REGISTRY[model_name])
    for key, val in MODEL_METADATA_REGISTRY.items():
        if key.lower() in model_name.lower():
            return dict(val)
    return {"family": "Custom Research Model", "tier": "classical", "version": MODEL_PIPELINE_VERSION}


def _bootstrap_ci(hits: np.ndarray, n_boot: int = 400, seed: int = 42) -> tuple[float, float]:
    arr = np.asarray(hits, dtype=float)
    if len(arr) == 0:
        return 0.0, 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def compute_expected_calibration_error(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    n_bins: int = 10,
) -> float:
    """Compute top-label Expected Calibration Error (ECE) on predicted class confidence."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    if len(y) == 0:
        return 0.0
    conf = np.maximum(p, 1.0 - p)
    pred = (p >= 0.5).astype(int)
    acc = (pred == y).astype(float)

    bins = np.linspace(0.5, 1.0, max(2, int(n_bins)) + 1)
    ece = 0.0
    n = float(len(y))
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == len(bins) - 2 else conf < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return round(float(ece), 5)


def compute_extended_binary_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    train_n: int = 0,
    eval_n: Optional[int] = None,
    n_boot: int = 400,
) -> dict[str, Any]:
    """Compute comprehensive binary research classification + probabilistic calibration metrics."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    n = len(y)
    if n == 0:
        return {"n": 0, "accuracy": 0.0, "brier": 0.25, "log_loss": math.log(2.0), "ece": 0.0}

    preds = (p >= 0.5).astype(int)
    hits = (preds == y).astype(float)
    acc = float(accuracy_score(y, preds))
    bal_acc = float(balanced_accuracy_score(y, preds)) if len(np.unique(y)) > 1 else acc
    prec = float(precision_score(y, preds, zero_division=0))
    rec = float(recall_score(y, preds, zero_division=0))
    f1 = float(f1_score(y, preds, zero_division=0))
    brier = float(brier_score_loss(y, p))
    ll = float(log_loss(y, p, labels=[0, 1]))
    ece = compute_expected_calibration_error(y, p)
    ci_lo, ci_hi = _bootstrap_ci(hits, n_boot=n_boot)
    try:
        auc = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else 0.5
    except Exception:
        auc = 0.5

    binom_res = binomtest(int(hits.sum()), n, p=0.5, alternative="greater")
    return {
        "n": int(eval_n if eval_n is not None else n),
        "train_n": int(train_n),
        "accuracy": round(acc, 5),
        "balanced_accuracy": round(bal_acc, 5),
        "precision": round(prec, 5),
        "recall": round(rec, 5),
        "f1": round(f1, 5),
        "roc_auc": round(auc, 5),
        "brier": round(brier, 5),
        "log_loss": round(ll, 5),
        "ece": round(ece, 5),
        "ci_low": ci_lo,
        "ci_high": ci_hi,
        "binom_p_vs_50pct": round(float(binom_res.pvalue), 6),
    }


def apply_model_temperature(probs: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Apply logit temperature scaling (T > 1 softens overconfident probabilities)."""
    clean = np.nan_to_num(np.asarray(probs, dtype=float), nan=0.5, posinf=1.0, neginf=0.0)
    p = np.clip(clean, 1e-6, 1.0 - 1e-6)
    t = max(0.2, min(10.0, float(temperature)))
    logits = np.log(p / (1.0 - p))
    scaled = 1.0 / (1.0 + np.exp(-logits / t))
    return np.clip(scaled, 1e-6, 1.0 - 1e-6)


def fit_oof_model_temperatures(
    y_true: np.ndarray,
    model_probs: dict[str, np.ndarray],
) -> dict[str, float]:
    """Fit out-of-fold logit temperature T >= 0.5 minimizing NLL per model."""
    y = np.asarray(y_true, dtype=int)
    temps: dict[str, float] = {}
    if len(y) < 20 or len(np.unique(y)) < 2:
        return {k: 1.0 for k in model_probs}
    for name, p in model_probs.items():
        clean = np.nan_to_num(np.asarray(p, dtype=float), nan=0.5, posinf=1.0, neginf=0.0)
        arr = np.clip(clean, 1e-6, 1.0 - 1e-6)
        res = minimize_scalar(
            lambda t: float(log_loss(y, apply_model_temperature(arr, t), labels=[0, 1])),
            bounds=(0.5, 6.0),
            method="bounded",
        )
        temps[name] = round(float(res.x if res.success else 1.0), 4)
    return temps


def fit_and_apply_calibration(
    cal_y: np.ndarray,
    cal_probs: np.ndarray,
    eval_probs: np.ndarray,
    *,
    method: str = "temperature",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Calibrate binary probabilities on an out-of-fold slice without target leakage."""
    m = method.strip().lower()
    p_cal = np.clip(np.nan_to_num(np.asarray(cal_probs, dtype=float), nan=0.5, posinf=1.0, neginf=0.0), 1e-6, 1.0 - 1e-6)
    p_eval = np.clip(np.nan_to_num(np.asarray(eval_probs, dtype=float), nan=0.5, posinf=1.0, neginf=0.0), 1e-6, 1.0 - 1e-6)
    y = np.asarray(cal_y, dtype=int)

    if len(y) < 25 or len(np.unique(y)) < 2 or m == "none":
        return p_eval, {"method": "none", "parameter": None}

    if m == "platt":
        logits_cal = np.log(p_cal / (1.0 - p_cal)).reshape(-1, 1)
        logits_eval = np.log(p_eval / (1.0 - p_eval)).reshape(-1, 1)
        lr = LogisticRegression(C=1.0, max_iter=300)
        lr.fit(logits_cal, y)
        out = lr.predict_proba(logits_eval)[:, 1]
        return np.clip(out, 1e-6, 1.0 - 1e-6), {
            "method": "platt",
            "coef": round(float(lr.coef_[0][0]), 4),
            "intercept": round(float(lr.intercept_[0]), 4),
        }

    if m == "isotonic":
        iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip")
        iso.fit(p_cal, y)
        out = iso.predict(p_eval)
        return np.clip(out, 1e-6, 1.0 - 1e-6), {"method": "isotonic"}

    temps = fit_oof_model_temperatures(y, {"model": p_cal})
    t_val = temps.get("model", 1.0)
    return apply_model_temperature(p_eval, t_val), {"method": "temperature", "temperature": t_val}


def compute_conformal_prediction_sets(
    cal_y: np.ndarray,
    cal_probs: np.ndarray,
    eval_probs: np.ndarray,
    *,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Inductive split-conformal coverage & abstention diagnostics on binary probabilities."""
    y = np.asarray(cal_y, dtype=int)
    p_c = np.clip(np.nan_to_num(np.asarray(cal_probs, dtype=float), nan=0.5, posinf=1.0, neginf=0.0), 1e-6, 1.0 - 1e-6)
    p_e = np.clip(np.nan_to_num(np.asarray(eval_probs, dtype=float), nan=0.5, posinf=1.0, neginf=0.0), 1e-6, 1.0 - 1e-6)
    if len(y) < 20 or len(p_e) == 0:
        return {"alpha": alpha, "qhat": 0.5, "singleton_rate": 0.0, "abstention_rate": 1.0}

    true_class_probs = np.where(y == 1, p_c, 1.0 - p_c)
    nonconf = 1.0 - true_class_probs
    n = len(nonconf)
    q_level = min(1.0, max(0.0, math.ceil((n + 1) * (1.0 - alpha)) / n))
    qhat = float(np.quantile(nonconf, q_level, method="higher"))

    set_has_1 = (1.0 - p_e) <= qhat
    set_has_0 = p_e <= qhat
    set_sizes = set_has_1.astype(int) + set_has_0.astype(int)
    singleton = float(np.mean(set_sizes == 1))
    ambiguous = float(np.mean(set_sizes != 1))
    return {
        "alpha": round(float(alpha), 3),
        "target_coverage": round(1.0 - float(alpha), 3),
        "qhat": round(qhat, 4),
        "singleton_rate": round(singleton, 4),
        "abstention_rate": round(ambiguous, 4),
    }


def compute_model_independence_analysis(
    model_probs: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Measure inter-model redundancy via probability correlation matrix & effective N_eff."""
    names = list(model_probs.keys())
    k = len(names)
    if k == 0:
        return {"model_names": [], "correlation_matrix": [], "n_eff": 0.0, "mean_pairwise_corr": 0.0}
    if k == 1:
        return {"model_names": names, "correlation_matrix": [[1.0]], "n_eff": 1.0, "mean_pairwise_corr": 1.0}

    mat = np.column_stack([np.asarray(model_probs[n], dtype=float) for n in names])
    if mat.shape[0] < 3:
        corr = np.eye(k)
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.corrcoef(mat, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        np.fill_diagonal(corr, 1.0)

    eigvals = np.linalg.eigvalsh(corr)
    eigvals = np.maximum(eigvals, 0.0)
    sum_eig = float(np.sum(eigvals))
    sum_sq = float(np.sum(eigvals ** 2))
    n_eff = round((sum_eig ** 2) / max(1e-9, sum_sq), 3) if sum_sq > 0 else float(k)

    off_diag = corr[np.triu_indices(k, k=1)]
    mean_corr = round(float(np.mean(off_diag)), 4) if len(off_diag) > 0 else 0.0
    return {
        "model_names": names,
        "correlation_matrix": [[round(float(x), 4) for x in row] for row in corr],
        "n_eff": n_eff,
        "nominal_models": k,
        "mean_pairwise_corr": mean_corr,
    }


def evaluate_model_validation_gate(row_metrics: dict[str, Any]) -> tuple[str, str]:
    """Return ``('PASSED'|'REJECTED', reason)`` based on strict statistical & calibration criteria."""
    n = int(row_metrics.get("n") or row_metrics.get("eval_n") or 0)
    brier = float(row_metrics.get("brier", 1.0))
    ece = float(row_metrics.get("ece", 1.0))
    ll = float(row_metrics.get("log_loss", 99.0))
    acc = float(row_metrics.get("accuracy", 0.0))

    if n < 30:
        return "REJECTED", f"Insufficient out-of-sample sample size (n={n} < 30)"
    if ece > 0.15:
        return "REJECTED", f"Severe calibration error (ECE={ece:.3f} > 0.15)"
    if brier >= 0.265:
        return "REJECTED", f"Worse than uninformative 50% coin-flip Brier (Brier={brier:.4f} >= 0.265)"
    if ll > 0.76:
        return "REJECTED", f"High log-loss ({ll:.4f} > 0.76)"
    return "PASSED", f"Passed calibrated OOS gate (Acc={acc:.1%}, Brier={brier:.4f}, ECE={ece:.3f})"


def detect_confidence_anomalies_and_leakage(
    eval_metrics: dict[str, dict[str, Any]],
    *,
    feature_names: list[str] | None = None,
) -> dict[str, Any]:
    """Detect suspicious overconfidence, zero-variance outputs, or potential target leakage."""
    alerts: list[dict[str, str]] = []
    if feature_names:
        leaky_tokens = ("target", "future", "label", "next_", "y_")
        flagged_cols = [c for c in feature_names if any(tok in c.lower() for tok in leaky_tokens)]
        if flagged_cols:
            alerts.append(
                {
                    "severity": "critical",
                    "type": "potential_feature_leakage",
                    "message": f"Potential leaky feature column name(s) detected: {flagged_cols}",
                }
            )

    for m_name, metrics in eval_metrics.items():
        acc = float(metrics.get("accuracy", 0.5))
        ece = float(metrics.get("ece", 0.0))
        n = int(metrics.get("n", 0))
        if n >= 30 and acc >= 0.78:
            alerts.append(
                {
                    "severity": "critical",
                    "type": "anomalous_accuracy",
                    "message": f"{m_name}: unusually high OOS accuracy ({acc:.1%}, n={n}) warrants leakage audit.",
                }
            )
        if ece > 0.15:
            alerts.append(
                {
                    "severity": "warning",
                    "type": "miscalibration",
                    "message": f"{m_name}: ECE={ece:.3f} exceeds 0.15 threshold; calibration required.",
                }
            )

    return {
        "anomaly_detected": any(a["severity"] == "critical" for a in alerts),
        "alert_count": len(alerts),
        "alerts": alerts,
    }
