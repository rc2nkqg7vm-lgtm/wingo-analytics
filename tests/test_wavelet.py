"""Unit tests for Continuous Wavelet Transform (CWT) time-frequency module."""

from __future__ import annotations

import numpy as np
import pandas as pd

from analytics.wavelet import continuous_wavelet_transform


class TestContinuousWaveletTransform:
    """Tests for Morlet wavelet decomposition."""

    def test_insufficient_data_returns_none(self) -> None:
        short_df = pd.DataFrame({"number": [1, 2, 3]})
        assert continuous_wavelet_transform(short_df) is None

    def test_cwt_structure_and_dimensions(self) -> None:
        rng = np.random.default_rng(123)
        numbers = rng.integers(0, 10, size=100)
        df = pd.DataFrame({"number": numbers})

        res = continuous_wavelet_transform(df, metric="number", min_period=2.0, max_period=32.0, num_scales=16)
        assert res is not None
        assert res["n"] == 100
        assert len(res["fourier_periods"]) == 16
        assert len(res["power_matrix"]) == 16
        assert len(res["global_power"]) == 16
        assert "dominant_period" in res
        assert "peak_power" in res
        assert res["peak_power"] >= 0.0

    def test_cwt_detects_sine_period(self) -> None:
        """Inject a known sinusoidal period of 8 draws and verify peak."""
        n = 128
        t = np.arange(n)
        # Period 8 sine wave
        sig = 5.0 + 4.0 * np.sin(2.0 * np.pi * t / 8.0)
        df = pd.DataFrame({"number": sig})

        res = continuous_wavelet_transform(df, metric="number", min_period=2.0, max_period=32.0, num_scales=32)
        assert res is not None
        # Dominant period should be close to 8.0 (+/- 2.0)
        assert 6.0 <= res["dominant_period"] <= 10.0
        assert res["global_p_value"] < 0.01

    def test_cwt_white_noise_fpr_calibration_and_segment_isolation(self) -> None:
        """White-noise false positive rate across 100 trials must stay calibrated (<= 8%), and gaps isolate blocks."""
        rng = np.random.default_rng(2026)
        false_positives = 0
        trials = 100
        for _ in range(trials):
            nums = rng.integers(0, 10, size=300)
            res = continuous_wavelet_transform(
                pd.DataFrame({"number": nums}),
                min_period=2.0,
                max_period=64.0,
                num_scales=16,
            )
            assert res is not None
            if res["significant_periods"]:
                false_positives += 1
        assert false_positives <= 8, f"Unacceptably high CWT white-noise FPR: {false_positives}/{trials}"

        # Segment isolation across period gap
        gap_df = pd.DataFrame(
            {
                "period": [f"20261112{i:04d}" for i in range(40)] + [f"20261112{i + 100:04d}" for i in range(40)],
                "number": rng.integers(0, 10, size=80),
            }
        )
        res_gap = continuous_wavelet_transform(gap_df, num_scales=16)
        assert res_gap is not None
        assert res_gap["has_contiguity_breaks"] is True
        assert res_gap["contiguous_segments"] == 2
