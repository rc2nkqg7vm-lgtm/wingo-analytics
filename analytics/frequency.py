"""Frequency analysis helpers for digit, colour, and Big/Small distributions.

Disclaimer: All statistics are purely descriptive summaries of historical data.
They do not predict future outcomes and should never be used as betting advice.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from core.analysis import (
    big_small_analysis,
    colour_analysis,
    number_distribution,
)


def digit_frequency(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return per-digit counts and chi-square test results.

    The returned DataFrame has one row per digit (0–9) with columns:
    number, count, observed_share, expected_count_if_uniform,
    ci95_low, ci95_high, digit_p_raw, digit_p_holm.
    """
    return number_distribution(frame)


def colour_frequency(frame: pd.DataFrame) -> pd.DataFrame:
    """Count how many records contain each colour tag (Red, Green, Violet).

    Because digits 0 and 5 carry two colours, totals across colours can
    exceed the number of records.
    """
    return colour_analysis(frame)


def big_small_frequency(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return Big/Small category counts and a binomial balance test."""
    return big_small_analysis(frame)
