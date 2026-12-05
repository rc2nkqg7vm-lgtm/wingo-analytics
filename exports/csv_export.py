"""CSV export utilities."""
from __future__ import annotations

from typing import Any

import pandas as pd

_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "\n")


def _sanitize_csv_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula triggers in string cells (OWASP CSV Injection)."""
    if isinstance(value, str):
        stripped = value.lstrip()
        if value.startswith(_CSV_FORMULA_PREFIXES) or stripped.startswith(_CSV_FORMULA_PREFIXES):
            return "'" + value
    return value


def _sanitize_csv_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    safe_df = df.copy()
    for col in safe_df.columns:
        if pd.api.types.is_object_dtype(safe_df[col]) or pd.api.types.is_string_dtype(safe_df[col]):
            safe_df[col] = safe_df[col].map(_sanitize_csv_cell)
    safe_df.columns = [_sanitize_csv_cell(col) if isinstance(col, str) else col for col in safe_df.columns]
    return safe_df


def export_normalized_csv(df: pd.DataFrame) -> bytes:
    """Export normalized records as CSV bytes with formula-injection neutralization."""
    return _sanitize_csv_dataframe(df).to_csv(index=False).encode("utf-8")


def export_frequency_table_csv(freq_table: pd.DataFrame) -> bytes:
    """Export a frequency analysis table as CSV bytes with formula-injection neutralization."""
    return _sanitize_csv_dataframe(freq_table).to_csv(index=False).encode("utf-8")
