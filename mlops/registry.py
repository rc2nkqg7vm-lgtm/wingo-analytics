"""Persistent DuckDB Model Registry with Versioning, Hashes, Promotion, and Rollback."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional
import uuid

from database.connection import get_db_path, scoped_connection
from database.schema import initialize_schema


def compute_code_hash(root_dirs: Optional[list[Path]] = None) -> str:
    """Compute a deterministic SHA-256 fingerprint across core ML/analytics code."""
    base = Path(__file__).resolve().parent.parent
    dirs = root_dirs or [base / "ml", base / "analytics", base / "compute"]
    h = hashlib.sha256()
    for d in dirs:
        if d.exists():
            for p in sorted(d.glob("*.py")):
                h.update(p.name.encode("utf-8"))
                h.update(p.read_bytes())
    return h.hexdigest()[:16]


class ModelRegistry:
    """Lifecycle registry storing trained artifacts, hashes, calibration methods, and champion flags."""

    def __init__(self, db_path: Optional[str | Path] = None) -> None:
        self.db_path = Path(db_path).resolve() if db_path is not None else get_db_path()

    def register_model(
        self,
        *,
        family: str,
        architecture: str,
        version: str,
        dataset_hash: str,
        hyperparameters: dict[str, Any],
        training_window_start: str,
        training_window_end: str,
        device_executed: str,
        metrics: dict[str, Any],
        calibration_method: str = "temperature",
        checkpoint_path: Optional[str] = None,
        stage: str = "candidate",
        is_champion: bool = False,
        code_hash: Optional[str] = None,
    ) -> dict[str, Any]:
        model_id = f"mdl_{family}_{uuid.uuid4().hex[:10]}"
        chash = code_hash or compute_code_hash()
        hp_json = json.dumps(hyperparameters, sort_keys=True, default=str)
        m_json = json.dumps(metrics, sort_keys=True, default=str)

        with scoped_connection(self.db_path, read_only=False, timeout=8.0) as conn:
            initialize_schema(conn)
            if is_champion:
                conn.execute(
                    "UPDATE model_registry SET is_champion = FALSE, stage = 'archived' WHERE family = ? AND (is_champion = TRUE OR stage = 'champion')",
                    [family],
                )
            conn.execute(
                """
                INSERT INTO model_registry (
                    model_id, family, architecture, version, code_hash, dataset_hash,
                    hyperparameters_json, training_window_start, training_window_end,
                    device_executed, checkpoint_path, is_champion, stage, metrics_json, calibration_method
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    model_id,
                    family,
                    architecture,
                    version,
                    chash,
                    dataset_hash,
                    hp_json,
                    training_window_start,
                    training_window_end,
                    device_executed,
                    checkpoint_path,
                    bool(is_champion),
                    stage,
                    m_json,
                    calibration_method,
                ],
            )
        return self.get_model(model_id) or {"model_id": model_id}

    def get_model(self, model_id: str) -> Optional[dict[str, Any]]:
        if not self.db_path.exists():
            return None
        with scoped_connection(self.db_path, read_only=True, timeout=5.0) as conn:
            tbl_rows = conn.execute(
                "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'model_registry'"
            ).fetchall()
            tbl = tbl_rows[0] if tbl_rows else None
            if not tbl or int(tbl[0]) == 0:
                return None
            df = conn.execute("SELECT * FROM model_registry WHERE model_id = ?", [model_id]).fetchdf()
        if df.empty:
            return None
        row = df.iloc[0].to_dict()
        row["hyperparameters"] = json.loads(row.get("hyperparameters_json") or "{}")
        row["metrics"] = json.loads(row.get("metrics_json") or "{}")
        return row

    def list_models(self, *, family: Optional[str] = None, stage: Optional[str] = None, limit: int = 100) -> list[dict[str, Any]]:
        if not self.db_path.exists():
            return []
        clauses = []
        params: list[Any] = []
        if family:
            clauses.append("family = ?")
            params.append(family)
        if stage:
            clauses.append("stage = ?")
            params.append(stage)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, int(limit)))
        with scoped_connection(self.db_path, read_only=True, timeout=5.0) as conn:
            tbl_rows = conn.execute(
                "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'model_registry'"
            ).fetchall()
            tbl = tbl_rows[0] if tbl_rows else None
            if not tbl or int(tbl[0]) == 0:
                return []
            df = conn.execute(
                f"SELECT * FROM model_registry{where} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchdf()
        out = []
        for _, r in df.iterrows():
            d = r.to_dict()
            d["hyperparameters"] = json.loads(d.get("hyperparameters_json") or "{}")
            d["metrics"] = json.loads(d.get("metrics_json") or "{}")
            out.append(d)
        return out

    def promote_to_champion(self, model_id: str, *, global_champion: bool = False) -> Optional[dict[str, Any]]:
        rec = self.get_model(model_id)
        if rec is None:
            return None
        with scoped_connection(self.db_path, read_only=False, timeout=8.0) as conn:
            conn.execute("BEGIN TRANSACTION")
            try:
                if global_champion:
                    conn.execute("UPDATE model_registry SET is_champion = FALSE")
                    conn.execute(
                        "UPDATE model_registry SET stage = 'archived' WHERE stage = 'champion' AND model_id != ?",
                        [model_id],
                    )
                else:
                    conn.execute("UPDATE model_registry SET is_champion = FALSE WHERE family = ?", [rec["family"]])
                    conn.execute(
                        "UPDATE model_registry SET stage = 'archived' WHERE family = ? AND stage = 'champion' AND model_id != ?",
                        [rec["family"], model_id],
                    )
                conn.execute(
                    "UPDATE model_registry SET is_champion = TRUE, stage = 'champion' WHERE model_id = ?",
                    [model_id],
                )
                conn.execute("COMMIT")
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise
        return self.get_model(model_id)

    def rollback_to_model(self, target_model_id: str) -> Optional[dict[str, Any]]:
        """Explicit rollback reinstating a previously archived/validated model as Champion."""
        return self.promote_to_champion(target_model_id, global_champion=False)

    def get_champion(self, family: Optional[str] = None) -> Optional[dict[str, Any]]:
        if not self.db_path.exists():
            return None
        with scoped_connection(self.db_path, read_only=True, timeout=5.0) as conn:
            tbl_rows = conn.execute(
                "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'model_registry'"
            ).fetchall()
            tbl = tbl_rows[0] if tbl_rows else None
            if not tbl or int(tbl[0]) == 0:
                return None
            if family:
                df = conn.execute(
                    "SELECT * FROM model_registry WHERE family = ? AND is_champion = TRUE ORDER BY created_at DESC LIMIT 1",
                    [family],
                ).fetchdf()
            else:
                df = conn.execute(
                    "SELECT * FROM model_registry WHERE is_champion = TRUE ORDER BY created_at DESC LIMIT 1"
                ).fetchdf()
        if df.empty:
            return None
        d = df.iloc[0].to_dict()
        d["hyperparameters"] = json.loads(d.get("hyperparameters_json") or "{}")
        d["metrics"] = json.loads(d.get("metrics_json") or "{}")
        return d
