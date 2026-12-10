"""CSV export utilities."""
from __future__ import annotations

from typing import Any

import pandas as pd

from core.ingest import sanitize_spreadsheet_cell


def _sanitize_csv_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula triggers in string cells (OWASP CSV Injection)."""
    return sanitize_spreadsheet_cell(value)


def _sanitize_csv_dataframe(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None:
        return pd.DataFrame()
    safe_df = df.copy()
    for col in safe_df.columns:
        if pd.api.types.is_object_dtype(safe_df[col]) or pd.api.types.is_string_dtype(safe_df[col]):
            safe_df[col] = safe_df[col].map(_sanitize_csv_cell)
    safe_df.columns = [_sanitize_csv_cell(col) if isinstance(col, str) else col for col in safe_df.columns]
    return safe_df


def export_normalized_csv(df: pd.DataFrame | None) -> bytes:
    """Export normalized records as CSV bytes with formula-injection neutralization."""
    return _sanitize_csv_dataframe(df).to_csv(index=False).encode("utf-8")


def export_frequency_table_csv(freq_table: pd.DataFrame | None) -> bytes:
    """Export a frequency analysis table as CSV bytes with formula-injection neutralization."""
    return _sanitize_csv_dataframe(freq_table).to_csv(index=False).encode("utf-8")
