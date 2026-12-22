"""HPO Experiment Manager (Optuna Bayesian TPE, Grid Search, Random Search).

Runs strictly over chronological purged splits within constrained RTX 3050
laptop resource budgets, persists every trial to DuckDB ``experiments``, and
reports the best validated configuration + actual executed hardware.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
import random
import time
from typing import Any, Optional
import uuid

import optuna
import pandas as pd

from database.connection import get_db_path, scoped_connection
from database.schema import initialize_schema
from ml.registry_models import run_unified_model_benchmark

optuna.logging.set_verbosity(optuna.logging.WARNING)

DEFAULT_SEARCH_SPACES: dict[str, dict[str, list[Any]]] = {
    "logistic_regression": {"C": [0.05, 0.25, 1.0, 4.0]},
    "random_forest": {"n_estimators": [60, 120, 180], "max_depth": [3, 5, 8], "min_samples_leaf": [2, 5]},
    "extra_trees": {"n_estimators": [60, 120, 180], "max_depth": [3, 5, 8]},
    "xgboost": {"n_estimators": [60, 120], "max_depth": [3, 5], "learning_rate": [0.03, 0.08]},
    "lightgbm": {"n_estimators": [60, 120], "max_depth": [3, 5], "learning_rate": [0.03, 0.08]},
    "catboost": {"iterations": [80, 140], "depth": [3, 5], "learning_rate": [0.03, 0.08]},
    "deep_resnet": {"hidden_dim": [64, 96], "depth": [2, 3], "epochs": [6, 10]},
    "deep_tcn": {"hidden_dim": [64, 96], "epochs": [6, 10]},
    "deep_transformer": {"hidden_dim": [64, 96], "epochs": [6, 10]},
}


class ExperimentManager:
    """Chronological HPO orchestrator logging every trial cleanly into DuckDB."""

    def __init__(self, db_path: Optional[str | Path] = None) -> None:
        self.db_path = Path(db_path).resolve() if db_path is not None else get_db_path()

    def run_hpo_study(
        self,
        df: pd.DataFrame,
        *,
        model_family: str,
        search_method: str = "optuna",  # "optuna" | "grid" | "random"
        max_trials: int = 4,
        dataset_hash: str = "unknown",
        prefer_gpu: bool = True,
        study_name: Optional[str] = None,
        seed: int = 42,
    ) -> dict[str, Any]:
        fid = model_family.lower().strip()
        method = search_method.lower().strip()
        if method not in {"optuna", "grid", "random"}:
            raise ValueError("search_method must be 'optuna', 'grid', or 'random'")

        space = DEFAULT_SEARCH_SPACES.get(fid, {})
        study_id = study_name or f"hpo_{fid}_{method}_{uuid.uuid4().hex[:6]}"
        budget = 1 if not space else max(1, min(16, int(max_trials)))
        trial_records: list[dict[str, Any]] = []

        def _eval_candidate(trial_num: int, hp: dict[str, Any]) -> dict[str, Any]:
            t0 = time.perf_counter()
            bench = run_unified_model_benchmark(
                df,
                families=[fid],
                train_fraction=0.70,
                purge_gap=5,
                calibration_method="temperature",
                prefer_gpu=prefer_gpu,
                hyperparams_by_family={fid: hp},
                random_state=seed + trial_num,
            )
            dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if bench.get("status") != "completed" or not bench.get("models"):
                rec = {
                    "experiment_id": f"exp_{uuid.uuid4().hex[:12]}",
                    "study_name": study_id,
                    "model_family": fid,
                    "search_method": method,
                    "dataset_hash": dataset_hash,
                    "trial_number": trial_num,
                    "hyperparameters": hp,
                    "objective_name": "brier_score",
                    "objective_value": 1.0,
                    "metrics": {},
                    "device_executed": "cpu",
                    "duration_ms": dur_ms,
                    "status": bench.get("status", "failed"),
                }
            else:
                mrow = bench["models"][0]
                rec = {
                    "experiment_id": f"exp_{uuid.uuid4().hex[:12]}",
                    "study_name": study_id,
                    "model_family": fid,
                    "search_method": method,
                    "dataset_hash": dataset_hash,
                    "trial_number": trial_num,
                    "hyperparameters": hp,
                    "objective_name": "brier_score",
                    "objective_value": float(mrow["brier"]),
                    "metrics": mrow,
                    "device_executed": str(mrow["executed_device"]),
                    "duration_ms": dur_ms,
                    "status": "completed",
                }
            self._persist_trial(rec)
            trial_records.append(rec)
            return rec

        if method == "optuna":
            sampler = optuna.samplers.TPESampler(seed=seed)
            study = optuna.create_study(direction="minimize", sampler=sampler)

            def _obj(trial: optuna.Trial) -> float:
                hp = {k: trial.suggest_categorical(k, vals) for k, vals in space.items()}
                rec = _eval_candidate(trial.number, hp)
                return float(rec["objective_value"])

            study.optimize(_obj, n_trials=budget)
        else:
            keys = list(space.keys())
            combos = [dict(zip(keys, prod)) for prod in itertools.product(*(space[k] for k in keys))] if keys else [{}]
            if method == "random":
                rng = random.Random(seed)
                rng.shuffle(combos)
            for idx, hp in enumerate(combos[:budget]):
                _eval_candidate(idx, hp)

        completed = [t for t in trial_records if t["status"] == "completed"]
        best = min(completed, key=lambda r: r["objective_value"]) if completed else None
        return {
            "study_name": study_id,
            "model_family": fid,
            "search_method": method,
            "trials_run": len(trial_records),
            "best_trial": best,
            "trials": trial_records,
        }

    def _persist_trial(self, rec: dict[str, Any]) -> None:
        with scoped_connection(self.db_path, read_only=False, timeout=8.0) as conn:
            initialize_schema(conn)
            conn.execute(
                """
                INSERT INTO experiments (
                    experiment_id, study_name, model_family, search_method, dataset_hash,
                    trial_number, hyperparameters_json, objective_name, objective_value,
                    metrics_json, device_executed, duration_ms, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    rec["experiment_id"],
                    rec["study_name"],
                    rec["model_family"],
                    rec["search_method"],
                    rec["dataset_hash"],
                    int(rec["trial_number"]),
                    json.dumps(rec["hyperparameters"], default=str),
                    rec["objective_name"],
                    float(rec["objective_value"]),
                    json.dumps(rec["metrics"], default=str),
                    rec["device_executed"],
                    float(rec["duration_ms"]),
                    rec["status"],
                ],
            )

    def list_experiments(self, *, study_name: Optional[str] = None, limit: int = 100) -> pd.DataFrame:
        if not self.db_path.exists():
            return pd.DataFrame()
        where = " WHERE study_name = ?" if study_name else ""
        params = [study_name, max(1, int(limit))] if study_name else [max(1, int(limit))]
        with scoped_connection(self.db_path, read_only=True, timeout=5.0) as conn:
            tbl_rows = conn.execute(
                "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'experiments'"
            ).fetchall()
            tbl = tbl_rows[0] if tbl_rows else None
            if not tbl or int(tbl[0]) == 0:
                return pd.DataFrame()
            return conn.execute(
                f"SELECT * FROM experiments{where} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchdf()
