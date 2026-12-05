"""Tests for analytics/frequency.py."""

from __future__ import annotations

import pandas as pd

from analytics.frequency import big_small_frequency, colour_frequency, digit_frequency


class TestDigitFrequency:
    """Digit (number) distribution checks."""

    def test_digit_frequency_sums_to_n(self, validated_df: pd.DataFrame) -> None:
        """Total counts across all digits must equal the number of records."""
        table, _result = digit_frequency(validated_df)
        total = int(table["count"].sum())
        assert total == len(validated_df), (
            f"Digit counts sum to {total}, expected {len(validated_df)}"
        )

    def test_digit_frequency_all_digits_present(self, validated_df: pd.DataFrame) -> None:
        """All ten digits (0–9) must appear in the frequency table."""
        table, _ = digit_frequency(validated_df)
        digits_present = set(table["number"].tolist())
        assert digits_present == set(range(10)), (
            f"Missing digits: {set(range(10)) - digits_present}"
        )


class TestColourFrequency:
    """Colour analysis checks."""

    def test_colour_frequency_not_exclusive(self, validated_df: pd.DataFrame) -> None:
        """Red + Green + Violet totals can exceed n because 0 and 5 carry two colours."""
        colour_table = colour_frequency(validated_df)
        colour_total = int(colour_table["records_with_colour"].sum())
        assert colour_total >= len(validated_df), (
            f"Colour total ({colour_total}) should be ≥ n ({len(validated_df)}) "
            "because digits 0 and 5 each have two colour tags"
        )


class TestBigSmallFrequency:
    """Big/Small category distribution checks."""

    def test_big_small_frequency_sums(self, validated_df: pd.DataFrame) -> None:
        """Big + Small must equal the total non-null big_small values."""
        bs_table, bs_result = big_small_frequency(validated_df)
        expected = int(validated_df["big_small"].notna().sum())
        actual = int(bs_table["count"].sum())
        assert actual == expected, (
            f"Big + Small = {actual}, expected {expected}"
        )
