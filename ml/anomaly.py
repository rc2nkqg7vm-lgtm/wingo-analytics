"""Unsupervised Classical Anomaly & Regime Models (Isolation Forest & One-Class SVM)."""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any, Optional

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


class UnsupervisedAnomalyWrapper:
    """Uniform wrapper for unsupervised novelty/regime anomaly detectors."""

    def __init__(
        self,
        *,
        family_id: str,
        display_name: str,
        detector: Any,
    ) -> None:
        self.family_id = family_id
        self.display_name = display_name
        self.detector_ = detector
        self.device_executed: str = "cpu"
        self.fallback_reason: Optional[str] = "CPU unsupervised scikit-learn detector"
        self.parameter_count: int = 0
        self._pos_prior: float = 0.5
        self._score_lo: float = -0.5
        self._score_hi: float = 0.5

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "UnsupervisedAnomalyWrapper":
        X_arr = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0)
        if len(X_arr) == 0 or X_arr.ndim < 2 or X_arr.shape[1] <= 0:
            raise ValueError(f"Anomaly model '{self.family_id}' requires non-empty 2D input.")
        if y is not None and len(y) > 0:
            self._pos_prior = float(np.clip(np.mean(y), 0.1, 0.9))
        # Cap one-class SVM to recent 1,200 rows to prevent quadratic memory & CPU stall
        X_fit = X_arr[-1200:] if (self.family_id == "one_class_svm" and len(X_arr) > 1200) else X_arr
        self.detector_.fit(X_fit)
        raw = self.detector_.decision_function(X_arr)
        self._score_lo = float(np.quantile(raw, 0.05))
        self._score_hi = float(np.quantile(raw, 0.95))
        self.parameter_count = int(X_arr.shape[1] * 32)
        return self

    def anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        """Return normalized anomaly scores in ``[0, 1]`` (higher = stronger novelty/shift)."""
        X_arr = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0)
        raw = self.detector_.decision_function(X_arr)
        span = max(1e-6, self._score_hi - self._score_lo)
        # sklearn decision_function is positive for inliers, negative for outliers
        norm_inlier = np.clip((raw - self._score_lo) / span, 0.0, 1.0)
        return 1.0 - norm_inlier

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        anom = self.anomaly_scores(X)
        p1 = np.clip(self._pos_prior + 0.08 * (0.5 - anom), 0.05, 0.95)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def save_checkpoint(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as fh:
            pickle.dump({"detector": self.detector_, "lo": self._score_lo, "hi": self._score_hi, "prior": self._pos_prior}, fh)
        return target

    def load_checkpoint(self, path: str | Path) -> "UnsupervisedAnomalyWrapper":
        with Path(path).open("rb") as fh:
            d = pickle.load(fh)
        self.detector_ = d["detector"]
        self._score_lo = float(d["lo"])
        self._score_hi = float(d["hi"])
        self._pos_prior = float(d["prior"])
        return self


def build_anomaly_model(
    family_id: str,
    *,
    hyperparams: Optional[dict[str, Any]] = None,
    random_state: int = 42,
) -> UnsupervisedAnomalyWrapper:
    hp = dict(hyperparams or {})
    fid = family_id.lower().strip()
    cpu_workers = max(1, min(4, (os.cpu_count() or 4)))
    if fid == "isolation_forest":
        det = IsolationForest(
            n_estimators=min(160, int(hp.get("n_estimators", 120))),
            contamination=float(hp.get("contamination", 0.08)),
            random_state=random_state,
            n_jobs=cpu_workers,
        )
        return UnsupervisedAnomalyWrapper(family_id=fid, display_name="Isolation Forest", detector=det)

    if fid == "one_class_svm":
        det = Pipeline([
            ("scaler", StandardScaler()),
            ("ocsvm", OneClassSVM(nu=float(hp.get("nu", 0.08)), kernel=str(hp.get("kernel", "rbf")), gamma="scale")),
        ])
        return UnsupervisedAnomalyWrapper(family_id=fid, display_name="One-Class SVM", detector=det)

    raise KeyError(f"Unknown classical anomaly family: '{family_id}'")
