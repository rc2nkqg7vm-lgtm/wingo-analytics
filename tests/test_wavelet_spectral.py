"""Unit tests for Multi-Scale Wavelet & Spectral Entropy module."""

import math
import numpy as np
from analytics.wavelet_spectral import compute_spectral_wavelet_features


def test_wavelet_spectral_short_input():
    res = compute_spectral_wavelet_features([1, 2, 3])
    assert res["spectral_entropy"] == 1.0
    assert not res["is_harmonic_candidate"]


def test_wavelet_spectral_harmonic_sine_detection():
    # Inject a periodic wave with period 8: 5 + 4*sin(2*pi*t/8)
    t = np.arange(128)
    sine_seq = 5.0 + 4.0 * np.sin(2.0 * math.pi * t / 8.0)
    res = compute_spectral_wavelet_features(sine_seq)

    assert res["is_harmonic_candidate"] is True
    # Dominant period should be close to 8 (+/- 1.5)
    assert 6.0 <= res["dominant_period"] <= 10.0
    assert res["spectral_entropy"] < 0.70
    assert res["harmonic_strength"] > 0.40


def test_wavelet_spectral_white_noise_high_entropy():
    # Pure uniform noise should have high spectral entropy
    rng = np.random.default_rng(42)
    noise = rng.integers(0, 10, size=200)
    res = compute_spectral_wavelet_features(noise)

    assert res["spectral_entropy"] > 0.80
    assert len(res["wavelet_detail_energies"]) == 3
