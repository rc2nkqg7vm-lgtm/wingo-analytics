"""JSON export utilities producing strict RFC-8259 compliant documents."""

from __future__ import annotations

import json
import math
from datetime import date, datetime, timezone
import platform
import sys
from typing import Any

import numpy as np
import pandas as pd
import scipy


def _sanitize_for_json(obj: Any) -> Any:
    """Recursively convert NumPy/Pandas types and sanitize NaN/Inf/NaT to null."""
    if obj is None or obj is pd.NA or obj is pd.NaT:
        return None
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if isinstance(obj, (set, frozenset)):
        return [_sanitize_for_json(v) for v in sorted(obj, key=str)]
    if isinstance(obj, pd.Timestamp):
        return None if pd.isna(obj) else obj.isoformat()
    if isinstance(obj, np.datetime64):
        return None if np.isnat(obj) else pd.Timestamp(obj).isoformat()
    if pd.api.types.is_scalar(obj):
        try:
            if pd.isna(obj):
                return None
        except (TypeError, ValueError):
            pass
    if isinstance(obj, pd.DataFrame):
        return [_sanitize_for_json(rec) for rec in obj.to_dict(orient="records")]
    if isinstance(obj, pd.Series):
        return [_sanitize_for_json(v) for v in obj.tolist()]
    if isinstance(obj, np.ndarray):
        return _sanitize_for_json(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    return str(obj) if not isinstance(obj, str) else obj


def get_runtime_provenance() -> dict[str, str]:
    """Return exact software environment metadata for reproducible reporting."""
    import duckdb

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "duckdb": duckdb.__version__,
    }


def export_diagnostics_json(
    source_label: str,
    quality: dict[str, Any],
    analysis: dict[str, Any],
) -> bytes:
    """Export retrospective statistical diagnostics as strict RFC-8259 JSON bytes."""
    export = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "provenance": get_runtime_provenance(),
        "source": source_label,
        "quality": quality,
        "number_test": analysis.get("number_test"),
        "big_small_test": analysis.get("big_small_test"),
        "colour_test": analysis.get("colour_test"),
        "runs_test": analysis.get("runs_test"),
        "transition_test": analysis.get("transition_test"),
        "temporal_test": analysis.get("temporal_test"),
        "entropy_analysis": analysis.get("entropy_analysis"),
        "multiple_testing": analysis.get("multiple_testing"),
        "disclaimer": analysis.get("disclaimer"),
    }
    return json.dumps(_sanitize_for_json(export), indent=2, allow_nan=False).encode("utf-8")
