"""Unit tests for multiple-testing corrections, bootstrap CI, and effect size (analytics.significance)."""

from __future__ import annotations

import numpy as np
import pytest

from analytics.significance import (
    benjamini_hochberg,
    bonferroni_correction,
    bootstrap_confidence_interval,
    effect_size_cohens_w,
    holm_correction,
    summary_of_tests,
)


class TestMultipleTestingCorrections:
    """Verify Holm, Benjamini-Hochberg, and Bonferroni p-value adjustments."""

    def test_empty_inputs_return_empty_lists(self) -> None:
        assert holm_correction([]) == []
        assert benjamini_hochberg([]) == []
        assert bonferroni_correction([]) == []

    def test_bonferroni_scales_and_clips(self) -> None:
        raw = [0.01, 0.20, 0.50]
        adj = bonferroni_correction(raw)
        assert adj == pytest.approx([0.03, 0.60, 1.0])

    def test_holm_step_down_preserves_order_and_monotonicity(self) -> None:
        raw = [0.40, 0.005, 0.03, 0.90]
        adj = holm_correction(raw)
        # m=4 sorted: 0.005*4=0.02, 0.03*3=0.09, 0.40*2=0.80, 0.90*1=0.90
        assert adj == pytest.approx([0.80, 0.02, 0.09, 0.90])
        assert all(0.0 <= a <= 1.0 for a in adj)

    def test_bh_controls_fdr_and_is_no_more_conservative_than_holm(self) -> None:
        raw = [0.001, 0.008, 0.039, 0.041, 0.55]
        bh = benjamini_hochberg(raw)
        holm = holm_correction(raw)
        bonf = bonferroni_correction(raw)
        assert len(bh) == len(raw)
        for p_raw, p_bh, p_holm, p_bonf in zip(raw, bh, holm, bonf):
            assert p_raw <= p_bh <= p_holm <= p_bonf <= 1.0


class TestBootstrapAndEffectSize:
    """Verify non-parametric bootstrap CIs and Cohen's w goodness-of-fit effect size."""

    def test_bootstrap_empty_or_none_returns_none(self) -> None:
        assert bootstrap_confidence_interval(np.array([]), np.mean) is None
        assert bootstrap_confidence_interval(None, np.mean) is None  # type: ignore[arg-type]

    def test_bootstrap_reproducible_and_brackets_mean(self) -> None:
        rng = np.random.default_rng(123)
        data = rng.normal(loc=5.0, scale=1.0, size=150)
        res1 = bootstrap_confidence_interval(data, np.mean, n_bootstrap=500, alpha=0.05, seed=42)
        res2 = bootstrap_confidence_interval(data, np.mean, n_bootstrap=500, alpha=0.05, seed=42)
        assert res1 is not None and res2 is not None
        assert res1 == res2
        point, low, high = res1
        assert low <= point <= high
        assert low < 5.2 and high > 4.8

    def test_effect_size_cohens_w_validation_and_values(self) -> None:
        assert effect_size_cohens_w(None, np.array([10.0])) is None  # type: ignore[arg-type]
        assert effect_size_cohens_w(np.array([10.0]), np.array([10.0, 10.0])) is None
        assert effect_size_cohens_w(np.array([]), np.array([])) is None
        assert effect_size_cohens_w(np.array([10.0, 0.0]), np.array([10.0, 0.0])) is None

        # Perfect match yields 0.0
        obs_exact = np.array([25.0, 25.0, 25.0, 25.0])
        exp_exact = np.array([25.0, 25.0, 25.0, 25.0])
        assert effect_size_cohens_w(obs_exact, exp_exact) == 0.0

        # Skewed 2-bin example: obs=(75, 25), exp=(50, 50) -> w = sqrt((0.25^2/0.5)*2) = 0.5
        w_skew = effect_size_cohens_w(np.array([75.0, 25.0]), np.array([50.0, 50.0]))
        assert w_skew == pytest.approx(0.5, abs=1e-6)


class TestSummaryOfTests:
    """Verify combined hypothesis summary table generation."""

    def test_empty_returns_none(self) -> None:
        assert summary_of_tests([]) is None

    def test_handles_nan_p_values_and_correction_modes(self) -> None:
        inputs = [
            {"name": "Chi-Square Digits", "statistic": 22.5, "p_value": 0.007},
            {"name": "Broken Test", "statistic": float("nan"), "p_value": float("nan")},
            {"name": "Binomial B/S", "statistic": 0.502, "p_value": 0.85},
        ]
        df_holm = summary_of_tests(inputs, alpha=0.05, correction="holm")
        assert df_holm is not None
        assert list(df_holm.columns) == ["name", "statistic", "p_value", "adjusted_p", "significant"]
        assert len(df_holm) == 3
        # Valid small p-value adjusted across 2 valid tests: 0.007 * 2 = 0.014 -> significant=True
        assert df_holm.loc[0, "adjusted_p"] == pytest.approx(0.014)
        assert bool(df_holm.loc[0, "significant"]) is True
        # NaN row preserved safely as non-significant
        assert np.isnan(df_holm.loc[1, "adjusted_p"])
        assert bool(df_holm.loc[1, "significant"]) is False

        df_none = summary_of_tests(inputs, alpha=0.05, correction="none")
        assert df_none is not None
        assert df_none.loc[0, "adjusted_p"] == pytest.approx(0.007)
