"""Unit tests for Bayesian Online Change-Point Detection (BOCPD) and PELT."""

from __future__ import annotations

import numpy as np
import pandas as pd

from analytics.changepoint import bayesian_online_changepoint_detection, pelt_segmentation


class TestBOCPD:
    """Tests for Adams & MacKay BOCPD."""

    def test_insufficient_data_returns_none(self) -> None:
        short_df = pd.DataFrame({"number": [1, 2, 3]})
        assert bayesian_online_changepoint_detection(short_df) is None

    def test_stable_sequence_has_low_cp_probabilities(self) -> None:
        rng = np.random.default_rng(777)
        bits = rng.integers(0, 2, size=150)
        df = pd.DataFrame({"number": bits, "big_small": ["Big" if b else "Small" for b in bits]})

        res = bayesian_online_changepoint_detection(df, hazard_rate=1.0 / 200.0, metric="big_small")
        assert res is not None
        assert res["n"] == 150
        assert len(res["changepoint_probabilities"]) == 150
        assert "map_run_lengths" in res
        # Average changepoint probability for stationary stream should be small (< 0.15)
        assert np.mean(res["changepoint_probabilities"]) < 0.15

    def test_sharp_regime_shift_detected(self) -> None:
        """First 60 draws mostly 0, then next 60 draws mostly 1."""
        part1 = [0] * 60
        part2 = [1] * 60
        bits = part1 + part2
        df = pd.DataFrame({"number": bits, "big_small": ["Big" if b else "Small" for b in bits]})

        res = bayesian_online_changepoint_detection(df, hazard_rate=1.0 / 100.0, metric="big_small")
        assert res is not None
        # Peak probability around index 60
        assert len(res["detected_changepoints"]) >= 1


class TestPELTSegmentation:
    """Tests for offline PELT segmentation."""

    def test_insufficient_data_returns_none(self) -> None:
        short_df = pd.DataFrame({"number": list(range(10))})
        assert pelt_segmentation(short_df) is None

    def test_pelt_homogeneous_series(self) -> None:
        rng = np.random.default_rng(888)
        numbers = rng.integers(0, 10, size=100)
        df = pd.DataFrame({"number": numbers})

        res = pelt_segmentation(df, penalty_factor=4.0, metric="number")
        assert res is not None
        assert res["n"] == 100
        assert res["num_segments"] >= 1

    def test_pelt_step_shift_detection(self) -> None:
        rng = np.random.default_rng(1234)
        s1 = rng.normal(2.0, 0.5, size=200)
        s2 = rng.normal(7.0, 0.5, size=200)
        df = pd.DataFrame({"number": np.concatenate([s1, s2])})

        res = pelt_segmentation(df, penalty_factor=3.0, metric="number")
        assert res is not None
        assert res["num_segments"] == 2
        assert len(res["changepoints"]) == 1
        assert abs(res["changepoints"][0] - 200) <= 5

    def test_pelt_enforces_min_segment_length_with_inf_dp_base(self) -> None:
        """Early outlier prefix [9,9,0,0] followed by constant [4]*40 must never emit length < min_size segments."""
        df = pd.DataFrame({"number": [9, 9, 0, 0] + [4] * 40})
        res = pelt_segmentation(df, penalty_factor=3.0, metric="number")
        assert res is not None
        for seg in res["segments"]:
            assert seg["count"] >= 5, f"Invalid segment shorter than min_size=5: {seg}"
        for cp in res["changepoints"]:
            assert cp >= 5 and cp <= len(df) - 5
