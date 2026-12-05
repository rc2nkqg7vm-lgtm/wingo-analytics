"""Unit tests for information-theoretic and algorithmic complexity functions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from analytics.complexity import (
    lempel_ziv_complexity,
    multiscale_entropy,
    permutation_entropy_and_complexity,
    sample_entropy,
)


class TestLempelZivComplexity:
    """Tests for LZ76 algorithmic complexity."""

    def test_insufficient_data_returns_none(self) -> None:
        short_df = pd.DataFrame({"number": [1, 2, 3]})
        assert lempel_ziv_complexity(short_df) is None
        assert lempel_ziv_complexity(None) is None  # type: ignore[arg-type]

    def test_random_sequence_has_high_complexity(self) -> None:
        rng = np.random.default_rng(42)
        n = 200
        bits = rng.integers(0, 2, size=n)
        df = pd.DataFrame({
            "number": bits * 7,
            "big_small": ["Big" if b else "Small" for b in bits],
        })

        res = lempel_ziv_complexity(df, metric="big_small")
        assert res is not None
        assert res["n"] == n
        assert "lz_complexity" in res
        assert "normalized_complexity" in res
        # For pseudo-random binary sequence, normalized complexity is typically > 0.65
        assert res["normalized_complexity"] > 0.65

    def test_periodic_sequence_has_low_complexity(self) -> None:
        n = 200
        # Low complexity repeating pattern: 1, 0, 1, 0...
        bits = [1, 0] * (n // 2)
        df = pd.DataFrame({
            "number": bits,
            "big_small": ["Big" if b else "Small" for b in bits],
        })

        res = lempel_ziv_complexity(df, metric="big_small")
        assert res is not None
        # Strongly compressed -> normalized complexity should be low (< 0.50)
        assert res["normalized_complexity"] < 0.50


class TestSampleEntropy:
    """Tests for non-self-matching Sample Entropy."""

    def test_insufficient_data_returns_none(self) -> None:
        short_df = pd.DataFrame({"number": list(range(10))})
        assert sample_entropy(short_df) is None

    def test_sample_entropy_evaluation(self) -> None:
        rng = np.random.default_rng(101)
        numbers = rng.integers(0, 10, size=150)
        df = pd.DataFrame({"number": numbers})

        res = sample_entropy(df, m=2, r=0.2, metric="number")
        assert res is not None
        assert res["n"] == 150
        assert res["m"] == 2
        assert "sample_entropy" in res
        if res["sample_entropy"] is not None:
            assert res["sample_entropy"] > 0


class TestMultiscaleEntropy:
    """Tests for MSE across scales."""

    def test_multiscale_entropy_scales(self) -> None:
        rng = np.random.default_rng(202)
        numbers = rng.integers(0, 10, size=120)
        df = pd.DataFrame({"number": numbers})

        res = multiscale_entropy(df, max_scale=4, m=2, r=0.2, metric="number")
        assert res is not None
        assert res["n"] == 120
        assert len(res["scales"]) >= 2
        assert res["scales"][0]["scale"] == 1


class TestPermutationEntropyAndComplexity:
    """Tests for Bandt-Pompe Permutation Entropy and (H, C) plane."""

    def test_insufficient_data_returns_none(self) -> None:
        short_df = pd.DataFrame({"number": [1, 2, 3]})
        assert permutation_entropy_and_complexity(short_df) is None

    def test_permutation_entropy_bounds(self) -> None:
        rng = np.random.default_rng(303)
        numbers = rng.integers(0, 10, size=200)
        df = pd.DataFrame({"number": numbers})

        res = permutation_entropy_and_complexity(df, d=3, tau=1, metric="number")
        assert res is not None
        assert 0.0 <= res["permutation_entropy"] <= 1.0
        assert 0.0 <= res["statistical_complexity"] <= 0.50
        assert "plane_regime" in res

    def test_permutation_entropy_constant_series_returns_zero_entropy(self) -> None:
        """Constant deterministic sequence must return H_norm = 0.0 and C_JS = 0.0 (no jitter noise inflation)."""
        df = pd.DataFrame({"number": [4] * 80})
        res = permutation_entropy_and_complexity(df, d=4, tau=1, metric="number")
        assert res is not None
        assert res["permutation_entropy"] == 0.0
        assert res["statistical_complexity"] == 0.0
        assert "Constant" in res["plane_regime"]
