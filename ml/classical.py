"""Classical & GBDT Model Families (11 Supervised Families) with Honest Device Reporting."""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any, Optional

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from analytics.gpu_models import XGBoostCUDAWrapper, count_estimator_parameters


class ClassicalEstimatorWrapper:
    """Uniform wrapper for scikit-learn, LightGBM, CatBoost, and XGBoost classifiers."""

    def __init__(
        self,
        *,
        family_id: str,
        display_name: str,
        estimator_builder: Any,
        requested_device: str = "cpu",
    ) -> None:
        self.family_id = family_id
        self.display_name = display_name
        self._builder = estimator_builder
        self.requested_device = requested_device
        self.device_executed: str = "cpu"
        self.fallback_reason: Optional[str] = None
        self.parameter_count: int = 0
        self.model_: Any = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ClassicalEstimatorWrapper":
        X_arr = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0)
        y_arr = np.asarray(y, dtype=np.int64)
        model, exec_dev, fb_reason = self._builder(X_arr, y_arr)
        self.model_ = model
        self.device_executed = exec_dev
        self.fallback_reason = fb_reason
        self.parameter_count = count_estimator_parameters(model)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError(f"Model '{self.family_id}' is not fitted.")
        X_arr = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0)
        return np.asarray(self.model_.predict_proba(X_arr), dtype=float)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError(f"Model '{self.family_id}' is not fitted.")
        X_arr = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0)
        return np.asarray(self.model_.predict(X_arr), dtype=int)

    def save_checkpoint(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as fh:
            pickle.dump({"model": self.model_, "device": self.device_executed, "params": self.parameter_count}, fh)
        return target

    def load_checkpoint(self, path: str | Path) -> "ClassicalEstimatorWrapper":
        with Path(path).open("rb") as fh:
            data = pickle.load(fh)
        self.model_ = data["model"]
        self.device_executed = data.get("device", "cpu")
        self.parameter_count = int(data.get("params", 0))
        return self


def _fit_catboost(X: np.ndarray, y: np.ndarray, params: dict[str, Any], prefer_gpu: bool) -> tuple[Any, str, Optional[str]]:
    import catboost as cb
    import torch

    use_gpu = bool(prefer_gpu and torch.cuda.is_available())
    common = {
        "iterations": int(params.get("iterations", 150)),
        "depth": int(params.get("depth", 5)),
        "learning_rate": float(params.get("learning_rate", 0.05)),
        "l2_leaf_reg": float(params.get("l2_leaf_reg", 3.0)),
        "random_seed": int(params.get("random_state", 42)),
        "allow_writing_files": False,
        "verbose": 0,
    }
    if use_gpu:
        try:
            clf = cb.CatBoostClassifier(**common, task_type="GPU")
            clf.fit(X, y)
            return clf, "cuda:0", None
        except Exception as exc:
            clf = cb.CatBoostClassifier(**common, task_type="CPU")
            clf.fit(X, y)
            return clf, "cpu", f"CatBoost GPU fallback to CPU: {str(exc)[:100]}"
    clf = cb.CatBoostClassifier(**common, task_type="CPU")
    clf.fit(X, y)
    return clf, "cpu", "CPU execution selected"


def _fit_lightgbm(X: np.ndarray, y: np.ndarray, params: dict[str, Any], prefer_gpu: bool) -> tuple[Any, str, Optional[str]]:
    import lightgbm as lgb

    clf = lgb.LGBMClassifier(
        n_estimators=int(params.get("n_estimators", 140)),
        max_depth=int(params.get("max_depth", 5)),
        num_leaves=int(params.get("num_leaves", 31)),
        learning_rate=float(params.get("learning_rate", 0.05)),
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=int(params.get("random_state", 42)),
        n_jobs=1,
        verbose=-1,
    )
    clf.fit(X, y)
    reason = "LightGBM PyPI wheel built CPU-only (-DUSE_GPU=1 absent)" if prefer_gpu else None
    return clf, "cpu", reason


def build_classical_model(
    family_id: str,
    *,
    hyperparams: Optional[dict[str, Any]] = None,
    prefer_gpu: bool = True,
    random_state: int = 42,
) -> ClassicalEstimatorWrapper:
    """Instantiate any of the 11 supervised classical/GBDT families cleanly."""
    hp = dict(hyperparams or {})
    hp.setdefault("random_state", random_state)
    fid = family_id.lower().strip()

    def _sk(pipe_or_clf: Any) -> Any:
        def _fit_fn(X: np.ndarray, y: np.ndarray) -> tuple[Any, str, Optional[str]]:
            pipe_or_clf.fit(X, y)
            return pipe_or_clf, "cpu", ("Classical CPU execution" if prefer_gpu else None)

        return _fit_fn

    cpu_workers = max(1, min(4, (os.cpu_count() or 4)))

    if fid == "logistic_regression":
        clf = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=float(hp.get("C", 1.0)), max_iter=300, random_state=random_state, n_jobs=cpu_workers)),
        ])
        return ClassicalEstimatorWrapper(family_id=fid, display_name="Logistic Regression", estimator_builder=_sk(clf))

    if fid == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=min(160, int(hp.get("n_estimators", 120))),
            max_depth=int(hp.get("max_depth", 6)),
            min_samples_leaf=int(hp.get("min_samples_leaf", 3)),
            random_state=random_state,
            n_jobs=cpu_workers,
        )
        return ClassicalEstimatorWrapper(family_id=fid, display_name="Random Forest", estimator_builder=_sk(clf))

    if fid == "extra_trees":
        clf = ExtraTreesClassifier(
            n_estimators=min(160, int(hp.get("n_estimators", 120))),
            max_depth=int(hp.get("max_depth", 6)),
            min_samples_leaf=int(hp.get("min_samples_leaf", 3)),
            random_state=random_state,
            n_jobs=cpu_workers,
        )
        return ClassicalEstimatorWrapper(family_id=fid, display_name="Extra Trees", estimator_builder=_sk(clf))

    if fid == "svm":
        def _fit_svm(X: np.ndarray, y: np.ndarray) -> tuple[Any, str, Optional[str]]:
            # Subsample recency window on large sets to prevent O(N^3) CPU stall
            if len(X) > 1200:
                X_in, y_in = X[-1200:], y[-1200:]
            else:
                X_in, y_in = X, y
            _, counts = np.unique(y_in, return_counts=True)
            min_cnt = int(counts.min()) if len(counts) > 0 else 1
            base_svc = SVC(C=float(hp.get("C", 1.0)), kernel=str(hp.get("kernel", "rbf")), random_state=random_state)
            if min_cnt >= 2:
                clf_svm = CalibratedClassifierCV(base_svc, cv=min(3, min_cnt), method="sigmoid")
            else:
                clf_svm = SVC(C=float(hp.get("C", 1.0)), kernel=str(hp.get("kernel", "rbf")), probability=True, random_state=random_state)
            pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf_svm)])
            pipe.fit(X_in, y_in)
            return pipe, "cpu", ("Classical CPU execution" if prefer_gpu else None)

        return ClassicalEstimatorWrapper(family_id=fid, display_name="SVM", estimator_builder=_fit_svm)

    if fid == "knn":
        clf = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=int(hp.get("n_neighbors", 15)), weights="distance")),
        ])
        return ClassicalEstimatorWrapper(family_id=fid, display_name="KNN", estimator_builder=_sk(clf))

    if fid == "decision_tree":
        clf = DecisionTreeClassifier(
            max_depth=int(hp.get("max_depth", 5)),
            min_samples_leaf=int(hp.get("min_samples_leaf", 5)),
            random_state=random_state,
        )
        return ClassicalEstimatorWrapper(family_id=fid, display_name="Decision Tree", estimator_builder=_sk(clf))

    if fid == "gradient_boosting":
        clf = GradientBoostingClassifier(
            n_estimators=int(hp.get("n_estimators", 100)),
            max_depth=int(hp.get("max_depth", 3)),
            learning_rate=float(hp.get("learning_rate", 0.05)),
            random_state=random_state,
        )
        return ClassicalEstimatorWrapper(family_id=fid, display_name="Gradient Boosting", estimator_builder=_sk(clf))

    if fid == "hist_gradient_boosting":
        clf = HistGradientBoostingClassifier(
            max_iter=int(hp.get("max_iter", 120)),
            max_depth=int(hp.get("max_depth", 5)),
            learning_rate=float(hp.get("learning_rate", 0.05)),
            random_state=random_state,
        )
        return ClassicalEstimatorWrapper(family_id=fid, display_name="HistGradientBoosting", estimator_builder=_sk(clf))

    if fid == "xgboost":
        def _fit_xgb(X: np.ndarray, y: np.ndarray) -> tuple[Any, str, Optional[str]]:
            w = XGBoostCUDAWrapper(
                n_estimators=int(hp.get("n_estimators", 140)),
                max_depth=int(hp.get("max_depth", 5)),
                learning_rate=float(hp.get("learning_rate", 0.05)),
                prefer_gpu=prefer_gpu,
                random_state=random_state,
            ).fit(X, y)
            return w, w.device_executed, w.fallback_reason

        return ClassicalEstimatorWrapper(family_id=fid, display_name="XGBoost", estimator_builder=_fit_xgb, requested_device="cuda:0" if prefer_gpu else "cpu")

    if fid == "lightgbm":
        return ClassicalEstimatorWrapper(
            family_id=fid,
            display_name="LightGBM",
            estimator_builder=lambda X, y: _fit_lightgbm(X, y, hp, prefer_gpu),
        )

    if fid == "catboost":
        return ClassicalEstimatorWrapper(
            family_id=fid,
            display_name="CatBoost",
            estimator_builder=lambda X, y: _fit_catboost(X, y, hp, prefer_gpu),
            requested_device="cuda:0" if prefer_gpu else "cpu",
        )

    raise KeyError(f"Unknown classical model family: '{family_id}'")
