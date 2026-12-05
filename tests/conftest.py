"""Shared pytest fixtures for WinGo Analytics tests."""

from __future__ import annotations

import pandas as pd
import pytest

from core.ingest import make_synthetic_history, normalize_records
from core.validation import validate_records


@pytest.fixture()
def sample_df() -> pd.DataFrame:
    """200 synthetic records (seed=7), raw — not yet normalized."""
    return make_synthetic_history(200, seed=7)


@pytest.fixture()
def small_df() -> pd.DataFrame:
    """20 synthetic records (seed=99), raw."""
    return make_synthetic_history(20, seed=99)


@pytest.fixture()
def empty_df() -> pd.DataFrame:
    """DataFrame with the correct columns but zero rows."""
    return pd.DataFrame(columns=["period", "number", "big_small", "colors"])


@pytest.fixture()
def validated_df(sample_df: pd.DataFrame) -> pd.DataFrame:
    """sample_df run through normalize → validate; only the clean frame."""
    normalized, _notes = normalize_records(sample_df)
    clean, _issues, _summary = validate_records(normalized)
    return clean
