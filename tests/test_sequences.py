"""Tests for analytics/sequences.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analytics.sequences import (
    autocorrelation,
    bitwise_and_xor_diagnostics,
    contiguity_transition_analysis,
    runs_test,
    transition_matrix,
)


class TestTransitionMatrix:
    """Transition matrix structural checks."""

    def test_transition_matrix_shape(self, validated_df: pd.DataFrame) -> None:
        """The transition matrix must be 10×10."""
        matrix, _ = transition_matrix(validated_df)
        assert matrix.shape == (10, 10), (
            f"Expected (10, 10), got {matrix.shape}"
        )

    def test_transition_counts_equal_n_minus_1(self, validated_df: pd.DataFrame) -> None:
        """Total transitions should equal len(df) − 1."""
        matrix, result = transition_matrix(validated_df)
        expected = len(validated_df) - 1
        actual = int(matrix.to_numpy().sum())
        assert actual == expected, (
            f"Transition count {actual} ≠ expected {expected}"
        )


class TestRunsTest:
    """Wald–Wolfowitz runs test checks."""

    def test_runs_test_returns_p_value(self, validated_df: pd.DataFrame) -> None:
        """The runs test p-value must be a float in [0, 1]."""
        result = runs_test(validated_df)
        p = result["p_value"]
        assert isinstance(p, float), f"p_value is {type(p)}, expected float"
        assert 0.0 <= p <= 1.0, f"p_value {p} is outside [0, 1]"


class TestAutocorrelation:
    """Autocorrelation shape checks."""

    def test_autocorrelation_shape(self, validated_df: pd.DataFrame) -> None:
        """Output should have exactly max_lag rows."""
        max_lag = 10
        acf_df = autocorrelation(validated_df, max_lag=max_lag)
        assert len(acf_df) == max_lag, (
            f"Expected {max_lag} rows, got {len(acf_df)}"
        )


class TestContiguityAndBitwiseDiagnostics:
    """Verify gap-aware transitions and 4-bit / Hamming XOR structure diagnostics."""

    def test_contiguity_excludes_period_outage_gaps(self) -> None:
        periods = [str(20261111100050000 + i) for i in range(20)] + [
            str(20261111100050070 + i) for i in range(15)
        ]
        nums = [(i * 3) % 10 for i in range(35)]
        df = pd.DataFrame({
            "period": periods,
            "number": nums,
            "big_small": ["Big" if d >= 5 else "Small" for d in nums],
        })
        res = contiguity_transition_analysis(df)
        assert res["gap_breaks"] == 1
        assert res["missing_rounds_total"] == 50
        # 34 adjacent pairs minus 1 across the outage = 33 contiguous transitions
        assert res["contiguous_pairs"] == 33
        assert int(np.asarray(res["matrix"]).sum()) == 33
        assert 0.0 <= float(res["p_value"]) <= 1.0

    def test_bitwise_and_xor_hamming_alternating_pattern(self) -> None:
        # 0 (0000) <-> 9 (1001): XOR is always 1001 (Hamming distance = 2 bits),
        # and bit 0 / bit 3 are 50% 1s, while bit 1 / bit 2 are always 0!
        df = pd.DataFrame({
            "period": [str(20261111100050000 + i) for i in range(40)],
            "number": [0 if i % 2 == 0 else 9 for i in range(40)],
            "big_small": ["Small" if i % 2 == 0 else "Big" for i in range(40)],
        })
        bw = bitwise_and_xor_diagnostics(df)
        assert bw["mean_xor_hamming"] == pytest.approx(2.0, abs=1e-6)
        assert len(bw["bit_stats"]) == 4
        b1 = next(b for b in bw["bit_stats"] if b["bit"] == "bit_1")
        assert b1["observed_one_rate"] == pytest.approx(0.0)
        assert b1["p_value"] < 0.01


def test_longest_streaks_preserves_multilabel_violet() -> None:
    import pandas as pd
    from analytics.sequences import longest_streaks
    from core.ingest import normalize_records

    raw = pd.DataFrame({
        "period": [f"20261101{i:04d}" for i in range(1, 101)],
        "number": [0, 5] * 50,
        "big_small": ["Small", "Big"] * 50,
        "colors": ["red|violet", "green|violet"] * 50,
    })
    df, _ = normalize_records(raw)
    res = longest_streaks(df)
    assert res["colour"]["value"] == "violet"
    assert res["colour"]["length"] == 100
    assert res["colour"]["per_colour_max_streak"] == {"red": 1, "green": 1, "violet": 100}


def test_autocorrelation_bounded_on_fragmented_segments() -> None:
    import pandas as pd
    from analytics.sequences import autocorrelation
    from core.ingest import normalize_records

    blocks = [
        pd.DataFrame({
            "period": [f"20261101{offset + i:04d}" for i in range(1, 11)],
            "number": [val] * 10,
        })
        for offset, val in [(0, 0), (30, 9), (60, 1), (90, 8)]
    ]
    df, _ = normalize_records(pd.concat(blocks, ignore_index=True))
    acf = autocorrelation(df, max_lag=3)
    assert not acf.empty
    assert (acf["autocorrelation"] >= -1.0 - 1e-9).all()
    assert (acf["autocorrelation"] <= 1.0 + 1e-9).all()
    assert int(acf.loc[acf["lag"] == 1, "n_pairs"].iloc[0]) == 36


def test_contiguity_transition_unsorted_and_cochran_adequate() -> None:
    import pandas as pd
    from analytics.sequences import contiguity_transition_analysis
    from core.ingest import make_synthetic_history, normalize_records

    raw = make_synthetic_history(120, seed=5)
    gapped = pd.concat([raw.iloc[:20], raw.iloc[30:]], ignore_index=True)
    shuffled = gapped.sample(frac=1.0, random_state=3).reset_index(drop=True)
    df, _ = normalize_records(shuffled)

    res = contiguity_transition_analysis(df)
    assert res["gap_breaks"] == 1
    assert res["missing_rounds_total"] == 10
    assert res["contiguous_pairs"] == 108
    assert isinstance(res["cochran_adequate"], bool)
