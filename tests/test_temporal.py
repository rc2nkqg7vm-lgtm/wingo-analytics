"""Tests for analytics/temporal.py."""

from __future__ import annotations

import pandas as pd

from analytics.temporal import cusum_analysis, rolling_entropy, segment_distribution


class TestSegmentDistribution:
    """Chronological segment checks."""

    def test_segment_distribution_segments(self, validated_df: pd.DataFrame) -> None:
        """With the default 5 chunks we must get exactly 5 distinct segments."""
        result = segment_distribution(validated_df, chunks=5)
        n_segments = result["segment"].nunique()
        assert n_segments == 5, (
            f"Expected 5 segments, got {n_segments}"
        )


class TestRollingEntropy:
    """Rolling entropy window checks."""

    def test_rolling_entropy_length(self, validated_df: pd.DataFrame) -> None:
        """Output length should be len(df) − window + 1."""
        window = 30
        result = rolling_entropy(validated_df, window=window)
        expected_len = len(validated_df) - window + 1
        assert len(result) == expected_len, (
            f"Expected {expected_len} rows, got {len(result)}"
        )


class TestCusumAnalysis:
    """CUSUM chart checks."""

    def test_cusum_analysis_starts_at_zero(self, validated_df: pd.DataFrame) -> None:
        """The first CUSUM value for each digit should be close to 0.

        Specifically it is (indicator − 0.1) for the very first draw,
        so it is either +0.9 or −0.1, which are the only two options.
        We check that the absolute value is ≤ 1.0 (i.e. ≈ 0).
        """
        result = cusum_analysis(validated_df)
        for digit in range(10):
            first_row = result[(result["digit"] == digit) & (result["position"] == 0)]
            assert len(first_row) == 1, (
                f"Missing first CUSUM row for digit {digit}"
            )
            cusum_val = first_row["cusum"].iloc[0]
            assert abs(cusum_val) <= 1.0, (
                f"First CUSUM for digit {digit} is {cusum_val}, expected close to 0"
            )


def test_sliding_chi_square_isolates_contiguous_blocks() -> None:
    import pandas as pd
    from core.ingest import normalize_records
    from evaluation.stability import sliding_chi_square

    b1 = pd.DataFrame({
        "period": [f"20261101{i:04d}" for i in range(1, 61)],
        "number": [i % 10 for i in range(60)],
    })
    b2 = pd.DataFrame({
        "period": [f"20261101{i:04d}" for i in range(100, 160)],
        "number": [i % 10 for i in range(60)],
    })
    df, _ = normalize_records(pd.concat([b1, b2], ignore_index=True))
    res = sliding_chi_square(df, window=50, step=10)
    assert set(res["segment_id"].tolist()) == {1, 2}
    assert len(res) == 4
    assert (res["window_end"] - res["window_start"] == 50).all()
