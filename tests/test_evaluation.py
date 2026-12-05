"""Tests for the evaluation engine (evaluation.holdout, evaluation.stability, evaluation.diagnostics)."""

from __future__ import annotations

import pandas as pd

from core.analysis import run_full_analysis
from core.ingest import make_synthetic_history, normalize_records
from core.validation import validate_records
from evaluation.diagnostics import compile_diagnostic_report, sensitivity_summary
from evaluation.holdout import (
    chronological_split,
    compare_big_small_rates,
    compare_digit_distributions,
    run_holdout_evaluation,
)
from evaluation.stability import (
    overall_stability_score,
    sliding_chi_square,
)


class TestHoldoutEvaluation:
    """Chronological split and partition comparison tests."""

    def test_chronological_split_proportions(self, validated_df: pd.DataFrame) -> None:
        """Split fraction should partition records into train and holdout."""
        train, holdout = chronological_split(validated_df, train_fraction=0.7)
        total = len(train) + len(holdout)
        assert total == len(validated_df)
        assert len(train) == int(len(validated_df) * 0.7)

    def test_compare_digit_distributions_returns_p_value(
        self, validated_df: pd.DataFrame
    ) -> None:
        """Digit distribution comparison should return a valid p-value."""
        train, holdout = chronological_split(validated_df, train_fraction=0.6)
        result = compare_digit_distributions(train, holdout)
        assert result["statistic"] is not None
        assert 0.0 <= result["p_value"] <= 1.0

    def test_compare_big_small_rates(self, validated_df: pd.DataFrame) -> None:
        """Big/Small rate comparison between partitions."""
        train, holdout = chronological_split(validated_df, train_fraction=0.5)
        result = compare_big_small_rates(train, holdout)
        assert result["p_value"] is not None
        assert 0.0 <= result["p_value"] <= 1.0

    def test_run_holdout_evaluation_full(self, validated_df: pd.DataFrame) -> None:
        """Full holdout evaluation pipeline."""
        results = run_holdout_evaluation(validated_df, train_fraction=0.7)
        assert "train_size" in results
        assert "holdout_size" in results
        assert "digit_comparison" in results
        assert "big_small_comparison" in results
        assert "disclaimer" in results


class TestStabilityDiagnostics:
    """Sliding-window stability checks."""

    def test_sliding_chi_square_windows(self, validated_df: pd.DataFrame) -> None:
        """Sliding chi-square should evaluate expected number of windows."""
        window, step = 50, 10
        df_res = sliding_chi_square(validated_df, window=window, step=step)
        expected_windows = (len(validated_df) - window) // step + 1
        assert len(df_res) == expected_windows
        assert "chi2_statistic" in df_res.columns
        assert "p_value" in df_res.columns

    def test_overall_stability_score(self, validated_df: pd.DataFrame) -> None:
        """Stability score should return a ratio in [0, 1]."""
        df_res = sliding_chi_square(validated_df, window=50, step=10)
        score_res = overall_stability_score(df_res, threshold=0.05)
        score = score_res["stability_score"]
        assert score is not None
        assert 0.0 <= score <= 1.0


class TestDiagnosticReport:
    """Diagnostic report aggregation and sensitivity checks."""

    def test_compile_diagnostic_report(self, validated_df: pd.DataFrame) -> None:
        """Should aggregate data quality, uniformity, and independence findings."""
        _clean, _issues, quality = validate_records(normalize_records(make_synthetic_history(100))[0])
        analysis = run_full_analysis(validated_df)
        report = compile_diagnostic_report(quality, analysis)

        assert "data_quality" in report
        assert "uniformity_tests" in report
        assert "independence_tests" in report
        assert "disclaimers" in report
        assert len(report["disclaimers"]) > 0

    def test_sensitivity_summary(self, validated_df: pd.DataFrame) -> None:
        """Sensitivity analysis across sample fractions."""
        summary = sensitivity_summary(validated_df, run_full_analysis, fractions=[0.5, 1.0])
        assert len(summary) == 2
        assert "fraction" in summary.columns
        assert "n_records" in summary.columns

    def test_diagnostics_quality_score_scale_and_falsy_zero_p(self) -> None:
        """diagnostics quality_score aligns with [0,100] and p_value_permutation=0.0 is not falsy-skipped."""
        quality = {"rows_uploaded": 100, "rows_usable": 90, "rows_excluded": 10}
        analysis = {
            "transition_test": {
                "transitions": 80,
                "statistic": 200.0,
                "p_value": 0.65,
                "p_value_permutation": 0.0,
                "cramers_v": 0.5,
                "cochran_adequate": False,
            },
            "temporal_test": {},
            "number_test": {},
            "big_small_test": {},
            "colour_test": {},
            "runs_test": {},
            "entropy_summary": {},
            "multiple_testing": {"tests": []},
            "disclaimer": "offline",
        }
        report = compile_diagnostic_report(quality, analysis)
        assert report["data_quality"]["quality_score"] == 90.0
        assert "no deviation" not in report["independence_tests"]["transition_independence"]["interpretation"].lower()

    def test_holdout_channel_isolation_chronological_split(self) -> None:
        """Multi-channel chronological_split splits each channel rather than mixing channels across partitions."""
        ch_a = make_synthetic_history(40, seed=1, channel_id="ch_alpha")
        ch_b = make_synthetic_history(40, seed=2, channel_id="ch_beta")
        combined = pd.concat([ch_b.iloc[::-1], ch_a.iloc[::-1]], ignore_index=True)
        norm, _ = normalize_records(combined)
        ho = run_holdout_evaluation(norm, train_fraction=0.7)
        train, holdout = chronological_split(norm, train_fraction=0.7)
        assert set(train["channel_id"].unique()) == {"ch_alpha", "ch_beta"}
        assert set(holdout["channel_id"].unique()) == {"ch_alpha", "ch_beta"}
        assert ho["per_channel"] is not None
        assert set(ho["per_channel"].keys()) == {"ch_alpha", "ch_beta"}


def test_overall_stability_score_reports_independent_subsample() -> None:
    from core.ingest import make_synthetic_history, normalize_records
    from evaluation.stability import overall_stability_score, sliding_chi_square

    df, _ = normalize_records(make_synthetic_history(150, seed=1))
    chi_res = sliding_chi_square(df, window=50, step=25)
    stab = overall_stability_score(chi_res)
    assert stab["windows_evaluated"] == 5
    assert stab["independent_windows"] == 3
    assert 0.0 <= stab["stability_score_independent"] <= 1.0
