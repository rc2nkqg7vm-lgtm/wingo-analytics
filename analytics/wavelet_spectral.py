"""Multi-Scale Wavelet Decomposition & Spectral Entropy Engine for WinGo Analytics.

Analyzes pseudo-random digit sequences to detect:
1. Multi-scale wavelet detail energies across dyadic decomposition levels.
2. Power Spectral Density (PSD) via Welch's periodogram.
3. Shannon Spectral Entropy H_spectral:
     H_spectral = -sum_{k} P_norm(f_k) * log2(P_norm(f_k))
   A collapse in spectral entropy indicates periodic PRNG state cycling or harmonic bias.
4. Dominant cycle frequency and harmonic strength.
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
from scipy import signal


def compute_spectral_wavelet_features(numbers: Sequence[int | float]) -> dict[str, Any]:
    """Compute multi-scale wavelet detail energies and Welch spectral entropy.

    Parameters
    ----------
    numbers : Sequence of numbers (e.g. historical draw digits or sizes).

    Returns
    -------
    Dictionary of spectral entropy, dominant period, harmonic strength, and wavelet band energies.
    """
    arr = np.asarray(numbers, dtype=np.float64)
    n = len(arr)
    if n < 16:
        return {
            "spectral_entropy": 1.0,
            "normalized_entropy": 1.0,
            "dominant_period": 0.0,
            "dominant_frequency": 0.0,
            "harmonic_strength": 0.0,
            "wavelet_detail_energies": [0.0, 0.0, 0.0],
            "is_harmonic_candidate": False,
        }

    # Center sequence around mean
    x = arr - np.mean(arr)

    # 1. Welch Periodogram for Power Spectral Density (PSD)
    nperseg = min(n, 64) if n >= 64 else (32 if n >= 32 else 16)
    freqs, psd = signal.welch(x, fs=1.0, nperseg=nperseg, scaling="density")

    # Drop DC component at frequency 0
    if len(freqs) > 1:
        f_active = freqs[1:]
        psd_active = psd[1:]
    else:
        f_active = freqs
        psd_active = psd

    psd_sum = float(np.sum(psd_active))
    if psd_sum > 1e-12:
        psd_norm = psd_active / psd_sum
        # Shannon Spectral Entropy
        spec_entropy = float(-np.sum(psd_norm * np.log2(np.clip(psd_norm, 1e-12, 1.0))))
        max_entropy = math.log2(len(psd_norm)) if len(psd_norm) > 1 else 1.0
        norm_entropy = float(np.clip(spec_entropy / max(1e-12, max_entropy), 0.0, 1.0))
        # Dominant frequency and period
        max_idx = int(np.argmax(psd_norm))
        dom_freq = float(f_active[max_idx])
        dom_period = float(1.0 / dom_freq) if dom_freq > 1e-6 else 0.0
        harmonic_strength = float(psd_norm[max_idx])
    else:
        norm_entropy = 1.0
        dom_freq = 0.0
        dom_period = 0.0
        harmonic_strength = 0.0

    # 2. Multi-Scale Dyadic Haar/Symlet Wavelet Detail Energies
    # Fast multi-resolution decomposition:
    # A_1, D_1 = (x[0::2] + x[1::2])/sqrt(2), (x[0::2] - x[1::2])/sqrt(2)
    energies: list[float] = []
    sig_curr = x.copy()
    for _ in range(3):
        if len(sig_curr) < 4:
            energies.append(0.0)
            continue
        half = len(sig_curr) // 2
        evens = sig_curr[: 2 * half : 2]
        odds = sig_curr[1 : 2 * half : 2]
        approx = (evens + odds) / math.sqrt(2.0)
        detail = (evens - odds) / math.sqrt(2.0)
        e_val = float(np.mean(detail**2)) if len(detail) > 0 else 0.0
        energies.append(round(e_val, 4))
        sig_curr = approx

    is_harmonic = bool(norm_entropy < 0.75 and harmonic_strength > 0.35)

    return {
        "spectral_entropy": round(norm_entropy, 4),
        "normalized_entropy": round(norm_entropy, 4),
        "dominant_period": round(dom_period, 2),
        "dominant_frequency": round(dom_freq, 4),
        "harmonic_strength": round(harmonic_strength, 4),
        "wavelet_detail_energies": energies,
        "is_harmonic_candidate": is_harmonic,
    }
