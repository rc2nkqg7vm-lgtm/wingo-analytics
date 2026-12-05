"""Unit tests for the Omission and Trend Analysis module."""

from __future__ import annotations

import pandas as pd
import pytest

from analytics.omission import (
    compute_bead_road,
    compute_omission_matrix,
    compute_omission_summary,
)


@pytest.fixture()
def sample_omission_df() -> pd.DataFrame:
    """Fixture providing sequential historical numbers for omission verification."""
    data = [
        {"period": "20261102001", "number": 3, "big_small": "Small", "colors": "green"},
        {"period": "20261102002", "number": 7, "big_small": "Big", "colors": "green"},
        {"period": "20261102003", "number": 3, "big_small": "Small", "colors": "green"},
        {"period": "20261102004", "number": 0, "big_small": "Small", "colors": "red|violet"},
        {"period": "20261102005", "number": 5, "big_small": "Big", "colors": "green|violet"},
        {"period": "20261102006", "number": 7, "big_small": "Big", "colors": "green"},
    ]
    return pd.DataFrame(data)


class TestOmissionMatrix:
    """Tests for the omission matrix generation."""

    def test_omission_matrix_dimensions_and_values(self, sample_omission_df: pd.DataFrame) -> None:
        mat = compute_omission_matrix(sample_omission_df)
        assert len(mat) == 6
        for d in range(10):
            assert str(d) in mat.columns

        # Row 0: number is 3 -> column '3' should be 0; all others 1
        r0 = mat.iloc[0]
        assert r0["3"] == 0
        assert r0["0"] == 1
        assert r0["7"] == 1

        # Row 1: number is 7 -> '7' is 0, '3' is 1
        r1 = mat.iloc[1]
        assert r1["7"] == 0
        assert r1["3"] == 1

        # Row 2: number is 3 -> '3' is 0, '7' is 1
        r2 = mat.iloc[2]
        assert r2["3"] == 0
        assert r2["7"] == 1

    def test_omission_matrix_empty_handling(self) -> None:
        mat = compute_omission_matrix(pd.DataFrame())
        assert mat.empty
        assert "0" in mat.columns


class TestOmissionSummary:
    """Tests for omission gap summary statistics."""

    def test_summary_metrics(self, sample_omission_df: pd.DataFrame) -> None:
        summary = compute_omission_summary(sample_omission_df)
        assert len(summary) == 10

        # Digit 3 appeared twice in 6 rounds
        d3 = summary[summary["digit"] == 3].iloc[0]
        assert d3["total_hits"] == 2
        assert d3["current_omission"] == 3  # hit at index 2, 3 rounds since (index 3, 4, 5)

        # Digit 9 never appeared
        d9 = summary[summary["digit"] == 9].iloc[0]
        assert d9["total_hits"] == 0
        assert d9["current_omission"] == 6
        assert pd.isna(d9["chi2_p_value"])
        assert d9["zero_hit_null_prob"] == pytest.approx(0.9 ** 6, rel=1e-4)


class TestBeadRoad:
    """Tests for authentic casino/lottery bead road calculation."""

    def test_bead_road_structure(self, sample_omission_df: pd.DataFrame) -> None:
        road = compute_bead_road(sample_omission_df, max_cols=10, max_rows=6)
        assert len(road) == 6
        assert len(road[0]) == 10

        # First entry is Small at (0, 0)
        assert road[0][0] is not None
        assert road[0][0]["big_small"] == "Small"

    def test_bead_road_shows_latest_draws_when_exceeding_grid_width(self) -> None:
        """Bead road must return the most recent max_cols columns rather than stopping at oldest draws."""
        rows = []
        # Create 60 strictly alternating Big/Small draws ("202611120001" .. "202611120060")
        # Passed in reverse order to also verify chronological sorting.
        for i in range(60, 0, -1):
            num = 8 if i % 2 == 0 else 1
            rows.append({
                "period": f"20261112{i:04d}",
                "number": num,
                "big_small": "Big" if num >= 5 else "Small",
                "colors": "red" if num == 8 else "green",
                "channel_id": "wingo_30s",
            })
        df = pd.DataFrame(rows)
        road = compute_bead_road(df, max_cols=10, max_rows=6)
        periods_shown = [road[0][c]["period"] for c in range(10) if road[0][c] is not None]
        assert periods_shown[0] == "202611120051"
        assert periods_shown[-1] == "202611120060"


def test_omission_removes_ks_and_ignores_left_censored_opening_gap() -> None:
    import pandas as pd
    from analytics.omission import compute_omission_summary
    from core.ingest import normalize_records

    non_seven = [0, 1, 2, 3, 4, 5, 6, 8, 9]
    nums = [non_seven[i % len(non_seven)] for i in range(60)]
    nums[40] = 7
    nums[50] = 7

    raw = pd.DataFrame({
        "period": [f"20261101{i:04d}" for i in range(1, 61)],
        "number": nums,
    })
    df, _ = normalize_records(raw)
    summary = compute_omission_summary(df)

    assert "ks_p_value" not in summary.columns
    assert "chi2_p_value" in summary.columns

    row7 = summary[summary["digit"] == 7].iloc[0]
    assert int(row7["total_hits"]) == 2
    # Only the single uncensored inter-hit gap (indices 40 -> 50 => 9 misses) counts; opening left-censored gap of 40 is excluded
    assert float(row7["completed_gap_mean"]) == 9.0
    assert float(row7["avg_omission"]) == 29.0
    assert int(row7["max_omission"]) == 40
