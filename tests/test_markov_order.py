"""Unit tests for Markov dependency order selection and high-order memory testing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from analytics.markov_order import markov_order_selection, second_order_contingency_test


class TestMarkovOrderSelection:
    """Tests for AIC / BIC Markov order model selection."""

    def test_insufficient_data_returns_none(self) -> None:
        short_df = pd.DataFrame({"number": [1, 2, 3]})
        assert markov_order_selection(short_df) is None

    def test_independent_sequence_selects_order_zero(self) -> None:
        """Independent Bernoulli draws should minimize BIC at order 0."""
        rng = np.random.default_rng(42)
        n = 300
        bits = rng.integers(0, 2, size=n)
        df = pd.DataFrame({
            "number": bits,
            "big_small": ["Big" if b else "Small" for b in bits],
        })

        res = markov_order_selection(df, max_order=3, metric="big_small")
        assert res is not None
        assert res["best_bic_order"] == 0
        assert len(res["models"]) == 4
        assert len(res["likelihood_ratio_tests"]) == 3

    def test_strongly_dependent_sequence_favors_higher_order(self) -> None:
        """A strictly repeating 2-step cycle (0, 1, 0, 1) has deterministic memory."""
        n = 200
        bits = [0, 1] * (n // 2)
        df = pd.DataFrame({
            "number": bits,
            "big_small": ["Big" if b else "Small" for b in bits],
        })

        res = markov_order_selection(df, max_order=2, metric="big_small")
        assert res is not None
        # Strong transition dependence -> order 1 or higher will improve likelihood drastically
        assert res["models"][1]["log_likelihood"] > res["models"][0]["log_likelihood"]


class TestSecondOrderContingencyTest:
    """Tests for 3-way conditional independence."""

    def test_insufficient_data_returns_none(self) -> None:
        short_df = pd.DataFrame({"number": list(range(10))})
        assert second_order_contingency_test(short_df) is None

    def test_independent_series_conditional_independence(self) -> None:
        rng = np.random.default_rng(99)
        bits = rng.integers(0, 2, size=200)
        df = pd.DataFrame({"number": bits, "big_small": ["Big" if b else "Small" for b in bits]})

        res = second_order_contingency_test(df, metric="big_small")
        assert res is not None
        assert "chi2_conditional" in res
        assert 0.0 <= res["p_value"] <= 1.0
        # Independent draws should not reject conditional independence
        assert res["p_value"] >= 0.01


def test_markov_free_parameters_uses_visited_contexts() -> None:
    import pandas as pd
    from analytics.markov_order import markov_order_selection
    from core.ingest import normalize_records

    raw = pd.DataFrame({
        "period": [f"20261101{i:04d}" for i in range(1, 121)],
        "number": [9] * 120,
        "big_small": ["Big"] * 120,
    })
    df, _ = normalize_records(raw)
    res = markov_order_selection(df, max_order=2, metric="big_small")
    assert res is not None
    by_order = {m["order"]: m for m in res["models"]}
    assert 1 in by_order and 2 in by_order
    for order in (1, 2):
        model = by_order[order]
        assert model["visited_contexts"] == 1
        assert model["free_parameters"] == 1
        assert model["theoretical_parameters"] == 2 ** order
        assert model["free_parameters"] < model["theoretical_parameters"]
