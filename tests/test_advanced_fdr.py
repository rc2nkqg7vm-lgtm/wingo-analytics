"""Unit tests for Storey's q-values and Monte Carlo permutation tests."""

from __future__ import annotations

import numpy as np

from analytics.advanced_fdr import permutation_test_serial_dependence, storey_q_values


class TestStoreyQValues:
    """Tests for Storey's positive FDR (pFDR)."""

    def test_empty_pvalues_returns_defaults(self) -> None:
        res = storey_q_values([])
        assert res["m"] == 0
        assert res["pi0"] == 1.0

    def test_uniform_null_pvalues(self) -> None:
        """Under the null, p-values are Uniform(0, 1) and pi_0 ~ 1.0."""
        rng = np.random.default_rng(42)
        p_vals = rng.uniform(0.01, 1.0, size=50)

        res = storey_q_values(p_vals)
        assert res["m"] == 50
        assert 0.70 <= res["pi0"] <= 1.0
        assert len(res["q_values"]) == 50
        # For null distribution, discoveries should be 0 or very small
        assert res["significant_at_01"] <= 2

    def test_strong_signals_detected(self) -> None:
        """Mix of true signals (p < 0.001) and nulls."""
        signals = [0.00001, 0.00002, 0.0001, 0.0005, 0.001]
        nulls = list(np.linspace(0.1, 0.95, 20))
        p_vals = signals + nulls

        res = storey_q_values(p_vals)
        assert res["significant_at_05"] >= 4
        assert res["pi0_estimate"] == res["pi0"]


class TestPermutationTest:
    """Tests for non-parametric Monte Carlo permutation test."""

    def test_permutation_null(self) -> None:
        rng = np.random.default_rng(123)
        series = rng.normal(size=100)

        res = permutation_test_serial_dependence(series, lag=1, n_permutations=200, seed=42)
        assert res["n"] == 100
        assert res["lag"] == 1
        assert 0.0 <= res["perm_p_value"] <= 1.0
