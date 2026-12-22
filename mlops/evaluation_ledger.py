"""Persistent Chronological Evaluation Ledger (Non-Actionable Out-of-Sample History)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional
import uuid

import pandas as pd

from database.connection import get_db_path, scoped_connection
from database.schema import initialize_schema


class EvaluationLedger:
    """Stores every calibrated chronological evaluation run cleanly in DuckDB."""

    def __init__(self, db_path: Optional[str | Path] = None) -> None:
        self.db_path = Path(db_path).resolve() if db_path is not None else get_db_path()

    def record_benchmark_results(
        self,
        benchmark_output: dict[str, Any],
        *,
        dataset_hash: str,
        channel_id: str = "default",
        model_ids_by_family: Optional[dict[str, str]] = None,
    ) -> list[str]:
        """Persist each evaluated model's metrics, calibration, CIs, N_eff, and gate status."""
        if benchmark_output.get("status") != "completed":
            return []

        n_eff = float((benchmark_output.get("independence") or {}).get("n_eff") or 0.0)
        split_start = str(benchmark_output.get("split_start_period") or "")
        split_end = str(benchmark_output.get("split_end_period") or "")
        cal_method = str(benchmark_output.get("calibration_method") or "temperature")
        eval_ids: list[str] = []

        with scoped_connection(self.db_path, read_only=False, timeout=8.0) as conn:
            initialize_schema(conn)
            for row in benchmark_output.get("models", []):
                eid = f"eval_{uuid.uuid4().hex[:12]}"
                fid = str(row["family_id"])
                mdl_id = (model_ids_by_family or {}).get(fid)
                passed = str(row.get("validation_status", "")).upper() == "PASSED"
                def _val_float(val: Any, default: float) -> float:
                    return float(val) if val is not None else default

                def _val_int(val: Any, default: int) -> int:
                    return int(val) if val is not None else default

                conn.execute(
                    """
                    INSERT INTO evaluation_ledger (
                        eval_id, model_id, model_family, dataset_hash, channel_id,
                        split_start_period, split_end_period, train_n, eval_n,
                        accuracy, precision_val, recall_val, f1_val,
                        brier_score, log_loss_val, ece, ci_low, ci_high,
                        n_eff, passed_gate, gate_reason, device_executed, calibration_method
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        eid,
                        mdl_id,
                        fid,
                        dataset_hash,
                        channel_id,
                        split_start,
                        split_end,
                        _val_int(row.get("train_n"), 0),
                        _val_int(row.get("n"), 0),
                        _val_float(row.get("accuracy"), 0.0),
                        _val_float(row.get("precision"), 0.0),
                        _val_float(row.get("recall"), 0.0),
                        _val_float(row.get("f1"), 0.0),
                        _val_float(row.get("brier"), 0.25),
                        _val_float(row.get("log_loss"), 0.693),
                        _val_float(row.get("ece"), 0.0),
                        _val_float(row.get("ci_low"), 0.0),
                        _val_float(row.get("ci_high"), 1.0),
                        n_eff,
                        passed,
                        str(row.get("validation_reason") or ""),
                        str(row.get("executed_device") or "cpu"),
                        cal_method,
                    ],
                )
                eval_ids.append(eid)
        return eval_ids

    def list_evaluations(
        self,
        *,
        model_family: Optional[str] = None,
        channel_id: Optional[str] = None,
        limit: int = 100,
    ) -> pd.DataFrame:
        if not self.db_path.exists():
            return pd.DataFrame()
        clauses = []
        params: list[Any] = []
        if model_family:
            clauses.append("model_family = ?")
            params.append(model_family)
        if channel_id:
            clauses.append("channel_id = ?")
            params.append(channel_id)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, int(limit)))
        with scoped_connection(self.db_path, read_only=True, timeout=5.0) as conn:
            tbl_rows = conn.execute(
                "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'evaluation_ledger'"
            ).fetchall()
            tbl = tbl_rows[0] if tbl_rows else None
            if not tbl or int(tbl[0]) == 0:
                return pd.DataFrame()
            return conn.execute(
                f"SELECT * FROM evaluation_ledger{where} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchdf()
