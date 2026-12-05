"""Tests for the ingestion module (core.ingest)."""

from __future__ import annotations

import pandas as pd
import pytest

from core.ingest import normalize_records


class TestSyntheticGeneration:
    """Verify that make_synthetic_history produces well-formed data."""

    def test_synthetic_has_all_columns(self, sample_df: pd.DataFrame) -> None:
        """All required columns must be present in synthetic output."""
        required = {"period", "number", "big_small", "colors"}
        assert required.issubset(
            set(sample_df.columns)
        ), f"Missing columns: {required - set(sample_df.columns)}"

    def test_synthetic_numbers_in_range(self, sample_df: pd.DataFrame) -> None:
        """Every number must be between 0 and 9 inclusive."""
        out_of_range = sample_df[~sample_df["number"].between(0, 9)]
        assert out_of_range.empty, (
            f"{len(out_of_range)} row(s) have numbers outside 0–9"
        )

    def test_synthetic_big_small_consistent(self, sample_df: pd.DataFrame) -> None:
        """Big must map to 5–9 and Small to 0–4."""
        for _, row in sample_df.iterrows():
            if row["big_small"] == "Big":
                assert 5 <= row["number"] <= 9, (
                    f"Period {row['period']}: number {row['number']} labelled Big"
                )
            elif row["big_small"] == "Small":
                assert 0 <= row["number"] <= 4, (
                    f"Period {row['period']}: number {row['number']} labelled Small"
                )


class TestNormalization:
    """Verify normalize_records behaviour."""

    def test_normalize_creates_int_numbers(self, sample_df: pd.DataFrame) -> None:
        """After normalization the number column should be integer-like."""
        normalized, _ = normalize_records(sample_df)
        assert pd.api.types.is_integer_dtype(normalized["number"]), (
            f"Expected integer dtype, got {normalized['number'].dtype}"
        )

    def test_normalize_missing_period_raises(self) -> None:
        """A DataFrame without a period column must raise ValueError."""
        df = pd.DataFrame({"number": [1, 2], "big_small": ["Small", "Small"]})
        with pytest.raises(ValueError, match="period"):
            normalize_records(df)

    def test_normalize_missing_number_raises(self) -> None:
        """A DataFrame without a number column must raise ValueError."""
        df = pd.DataFrame({"period": ["A", "B"], "big_small": ["Small", "Small"]})
        with pytest.raises(ValueError, match="number"):
            normalize_records(df)

    def test_header_alias_resolution(self) -> None:
        """Aliased column names should be mapped to canonical names."""
        df = pd.DataFrame({
            "issue": ["P1", "P2"],
            "digit": [3, 7],
            "size": ["Small", "Big"],
            "colour": ["green", "green"],
        })
        normalized, _ = normalize_records(df)
        assert "period" in normalized.columns, "issue → period alias not resolved"
        assert "number" in normalized.columns, "digit → number alias not resolved"
        assert "big_small" in normalized.columns, "size → big_small alias not resolved"
        assert "colors" in normalized.columns, "colour → colors alias not resolved"

    def test_alias_column_collision_coalescing_and_invalid_tokens(self) -> None:
        """Duplicate alias columns (color + colour) coalesce cleanly without duplicate column labels, preserving invalid tokens."""
        df = pd.DataFrame({
            "period": ["P1", "P2", "P3"],
            "number": [1, 5, 8],
            "color": ["green", None, "amber"],
            "colour": ["red", "green|violet", "red"],
        })
        normalized, notes = normalize_records(df)
        assert list(normalized.columns).count("colors") == 1
        assert normalized["colors"].tolist() == ["green", "green|violet", ""]
        assert normalized["_invalid_color_tokens"].tolist()[2] == "amber"
        assert notes
