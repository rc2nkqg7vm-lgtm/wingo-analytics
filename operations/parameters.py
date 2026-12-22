"""Central Validated Parameter Manager with DuckDB `parameter_history` Audit Trail."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import threading
from typing import Any, Optional
import uuid

import pandas as pd

from database.connection import get_db_path, scoped_connection
from database.schema import initialize_schema


@dataclass(frozen=True)
class ParameterSpec:
    group: str
    key: str
    default: Any
    value_type: str  # "float", "int", "str", "bool"
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    choices: Optional[tuple[str, ...]] = None
    requires_retrain: bool = False
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


PARAMETER_SPECS: dict[tuple[str, str], ParameterSpec] = {
    ("ingestion", "poll_interval_s"): ParameterSpec("ingestion", "poll_interval_s", 30.0, "float", 1.0, 3600.0, None, False, "Primary API polling cadence (seconds)"),
    ("ingestion", "queue_max_items"): ParameterSpec("ingestion", "queue_max_items", 10000, "int", 100, 500000, None, False, "Persistent ingestion queue capacity"),
    ("ingestion", "overflow_policy"): ParameterSpec("ingestion", "overflow_policy", "drop_oldest", "str", None, None, ("drop_oldest", "reject_new"), False, "Bounded queue backpressure policy"),
    ("time_service", "drift_alert_ms"): ParameterSpec("time_service", "drift_alert_ms", 5000.0, "float", 250.0, 60000.0, None, False, "Server vs UTC clock drift alert threshold (ms)"),
    ("compute", "prefer_gpu"): ParameterSpec("compute", "prefer_gpu", True, "bool", None, None, None, False, "Prefer RTX CUDA execution when available"),
    ("compute", "max_vram_fraction"): ParameterSpec("compute", "max_vram_fraction", 0.78, "float", 0.25, 0.95, None, False, "Maximum GPU VRAM allocation fraction"),
    ("mlops", "calibration_method"): ParameterSpec("mlops", "calibration_method", "temperature", "str", None, None, ("temperature", "platt", "isotonic", "none"), True, "OOF probability calibration strategy"),
    ("mlops", "purge_gap"): ParameterSpec("mlops", "purge_gap", 5, "int", 1, 50, None, True, "Chronological CV purge gap between train/cal/eval"),
    ("mlops", "drift_psi_threshold"): ParameterSpec("mlops", "drift_psi_threshold", 0.20, "float", 0.05, 1.0, None, False, "Population Stability Index drift trigger"),
    ("mlops", "retrain_cooldown_s"): ParameterSpec("mlops", "retrain_cooldown_s", 600.0, "float", 30.0, 86400.0, None, False, "Minimum cooldown between drift-triggered retrains"),
    ("mlops", "hpo_max_trials"): ParameterSpec("mlops", "hpo_max_trials", 6, "int", 1, 32, None, False, "Maximum HPO trials per laptop run"),
    ("mlops", "gpu_mode"): ParameterSpec("mlops", "gpu_mode", "default", "str", None, None, ("default", "pro", "high_performance"), True, "RTX GPU compute tier: default / pro / high_performance"),
    ("mlops", "auto_train_live"): ParameterSpec("mlops", "auto_train_live", True, "bool", None, None, None, False, "Continuously retrain GPU ensemble on new live WinGo draws"),
    ("mlops", "markov_max_order"): ParameterSpec("mlops", "markov_max_order", 5, "int", 1, 7, None, True, "Maximum Markov Chain context order (lags 1..K)"),
    ("mlops", "markov_alpha"): ParameterSpec("mlops", "markov_alpha", 1.25, "float", 0.05, 25.0, None, True, "Multi-parameter Markov Dirichlet smoothing prior (alpha)"),
    ("mlops", "markov_decay_halflife"): ParameterSpec("mlops", "markov_decay_halflife", 600, "int", 50, 20000, None, True, "Recency exponential decay half-life in draws"),
    ("mlops", "markov_temperature"): ParameterSpec("mlops", "markov_temperature", 1.0, "float", 0.3, 4.0, None, True, "Markov probability calibration softmax temperature"),
    ("operations", "alert_cooldown_s"): ParameterSpec("operations", "alert_cooldown_s", 120.0, "float", 5.0, 3600.0, None, False, "Notification deduplication cooldown (seconds)"),
    ("operations", "auth_required"): ParameterSpec("operations", "auth_required", False, "bool", None, None, None, False, "Require RBAC credentials on control actions"),
    ("operations", "target_website"): ParameterSpec("operations", "target_website", "https://yaarwin1.com/#/saasLottery/WinGo?gameCode=WinGo_30S&lottery=WinGo", "str", None, None, None, False, "Primary live WinGo website URL"),
    ("operations", "api_endpoint_url"): ParameterSpec("operations", "api_endpoint_url", "https://api.yaarwapi62in.com/api/webapi", "str", None, None, None, False, "Primary live WinGo upstream REST API endpoint"),
    ("operations", "custom_api_key_header"): ParameterSpec("operations", "custom_api_key_header", "X-API-Key", "str", None, None, None, False, "Header name for optional external API key auth (value stays in env/runtime)"),
}


class ParameterManager:
    """Thread-safe parameter store enforcing type/bounds validation and full change history."""

    def __init__(self, db_path: Optional[str | Path] = None) -> None:
        self.db_path = Path(db_path).resolve() if db_path is not None else get_db_path()
        self._lock = threading.RLock()
        self._values: dict[tuple[str, str], Any] = {k: spec.default for k, spec in PARAMETER_SPECS.items()}
        self._last_db_sig: Optional[tuple[int, int, int, int]] = None
        self._load_latest_from_db()

    def _compute_db_sig(self) -> Optional[tuple[int, int, int, int]]:
        try:
            st = self.db_path.stat()
            wal_path = self.db_path.with_suffix(self.db_path.suffix + ".wal")
            if wal_path.exists():
                wst = wal_path.stat()
                return (int(st.st_mtime_ns), int(st.st_size), int(wst.st_mtime_ns), int(wst.st_size))
            return (int(st.st_mtime_ns), int(st.st_size), 0, 0)
        except OSError:
            return None

    def _load_latest_from_db(self) -> None:
        if not self.db_path.exists():
            return
        sig = self._compute_db_sig()
        try:
            with scoped_connection(self.db_path, read_only=True, timeout=3.0) as conn:
                tbl_rows = conn.execute(
                    "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'parameter_history'"
                ).fetchall()
                row = tbl_rows[0] if tbl_rows else None
                if not row or int(row[0]) == 0:
                    return
                df = conn.execute(
                    """
                    SELECT param_group, param_key, new_value_json
                    FROM parameter_history
                    ORDER BY changed_at ASC
                    """
                ).fetchdf()
            with self._lock:
                for _, r in df.iterrows():
                    k = (str(r["param_group"]), str(r["param_key"]))
                    if k in PARAMETER_SPECS:
                        self._values[k] = json.loads(str(r["new_value_json"]))
                self._last_db_sig = sig
        except Exception:
            pass

    def refresh_if_stale(self) -> None:
        """Reload parameter overrides from DuckDB if the database or its WAL file changed."""
        if not self.db_path.exists():
            return
        sig = self._compute_db_sig()
        if sig is None:
            return
        with self._lock:
            if sig == self._last_db_sig:
                return
        self._load_latest_from_db()

    def _validate(self, spec: ParameterSpec, raw_val: Any) -> Any:
        if spec.value_type == "bool":
            if isinstance(raw_val, str):
                val = raw_val.strip().lower() in {"1", "true", "yes", "on"}
            else:
                val = bool(raw_val)
            return val
        if spec.value_type == "int":
            val = int(raw_val)
            if spec.min_val is not None and val < int(spec.min_val):
                raise ValueError(f"{spec.group}.{spec.key} must be >= {int(spec.min_val)}")
            if spec.max_val is not None and val > int(spec.max_val):
                raise ValueError(f"{spec.group}.{spec.key} must be <= {int(spec.max_val)}")
            return val
        if spec.value_type == "float":
            val = float(raw_val)
            if not math.isfinite(val):
                raise ValueError(f"{spec.group}.{spec.key} must be finite")
            if spec.min_val is not None and val < float(spec.min_val):
                raise ValueError(f"{spec.group}.{spec.key} must be >= {spec.min_val}")
            if spec.max_val is not None and val > float(spec.max_val):
                raise ValueError(f"{spec.group}.{spec.key} must be <= {spec.max_val}")
            return val
        val_s = str(raw_val).strip()
        if spec.key in {"target_website", "api_endpoint_url"} and val_s:
            from operations.notifications import validate_external_url

            if not validate_external_url(val_s, allow_localhost=True):
                raise ValueError(f"{spec.group}.{spec.key} must be a valid safe http(s) URL")
        if spec.choices and val_s not in spec.choices:
            raise ValueError(f"{spec.group}.{spec.key} must be one of {spec.choices}")
        return val_s

    def get(self, group: str, key: str) -> Any:
        with self._lock:
            if (group, key) not in PARAMETER_SPECS:
                raise KeyError(f"Unknown parameter '{group}.{key}'")
            return self._values[(group, key)]

    def get_all(self) -> list[dict[str, Any]]:
        with self._lock:
            out = []
            for k, spec in PARAMETER_SPECS.items():
                d = spec.to_dict()
                d["value"] = self._values[k]
                out.append(d)
            return out

    def set_parameter(
        self,
        group: str,
        key: str,
        new_value: Any,
        *,
        actor: str = "system",
        reason: str = "config_update",
    ) -> dict[str, Any]:
        spec = PARAMETER_SPECS.get((group, key))
        if spec is None:
            raise KeyError(f"Unknown parameter '{group}.{key}'")
        validated = self._validate(spec, new_value)
        with self._lock:
            old_val = self._values[(group, key)]
            self._values[(group, key)] = validated

        cid = f"prm_{uuid.uuid4().hex[:10]}"
        with scoped_connection(self.db_path, read_only=False, timeout=8.0) as conn:
            initialize_schema(conn)
            conn.execute(
                """
                INSERT INTO parameter_history (
                    change_id, param_group, param_key, old_value_json, new_value_json,
                    actor, reason, requires_retrain
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    cid,
                    group,
                    key,
                    json.dumps(old_val),
                    json.dumps(validated),
                    actor,
                    reason,
                    bool(spec.requires_retrain),
                ],
            )
        return {
            "change_id": cid,
            "group": group,
            "key": key,
            "old_value": old_val,
            "new_value": validated,
            "requires_retrain": spec.requires_retrain,
            "actor": actor,
            "reason": reason,
        }

    def get_history(self, limit: int = 100) -> pd.DataFrame:
        if not self.db_path.exists():
            return pd.DataFrame()
        with scoped_connection(self.db_path, read_only=True, timeout=5.0) as conn:
            return conn.execute(
                "SELECT * FROM parameter_history ORDER BY changed_at DESC LIMIT ?",
                [max(1, int(limit))],
            ).fetchdf()
