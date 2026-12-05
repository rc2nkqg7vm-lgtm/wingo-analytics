"""Continuous Morlet Wavelet spectral transform with Torrence-Compo significance thresholds."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from core.temporal import split_contiguous_blocks


def _validate_df(df: pd.DataFrame, min_rows: int = 32) -> bool:
    if df is None or df.empty or len(df) < min_rows:
        return False
    return "number" in df.columns


def _extract_metric_series(frame: pd.DataFrame, metric: str) -> np.ndarray:
    if metric == "big_small" and "big_small" in frame.columns:
        return frame["big_small"].dropna().map({"Big": 1.0, "Small": 0.0}).dropna().to_numpy(dtype=float)
    if metric == "parity":
        return (frame["number"].dropna().astype(int).to_numpy() % 2).astype(float)
    return frame["number"].dropna().astype(float).to_numpy()


def continuous_wavelet_transform(
    df: pd.DataFrame,
    metric: str = "number",
    min_period: float = 2.0,
    max_period: float = 64.0,
    num_scales: int = 32,
    omega0: float = 6.0,
) -> dict[str, Any] | None:
    """Compute segment-isolated Morlet CWT spectrum with family-wise white-noise calibration.

    Each contiguous block is transformed independently so wavelets never bridge across
    outage gaps or channel boundaries. Significance thresholds apply Parseval zero-pad
    normalization and Sidak family-wise error control across effective Morlet scales.
    """
    if not _validate_df(df, min_rows=32):
        return None

    blocks = split_contiguous_blocks(df, min_len=1)
    contiguous_segments = len(blocks)
    has_breaks = contiguous_segments > 1

    seg_arrays = [_extract_metric_series(seg, metric) for seg in blocks]
    seg_arrays = [arr for arr in seg_arrays if len(arr) >= 16]
    if not seg_arrays:
        return None

    all_vals = np.concatenate(seg_arrays)
    n = len(all_vals)
    if n < 32:
        return None

    mean_x = float(np.mean(all_vals))
    var_x = float(np.var(all_vals))
    if var_x <= 1e-12:
        return None
    std_x = math.sqrt(var_x)

    max_block_n = max(len(arr) for arr in seg_arrays)
    max_p = min(float(max_period), max(4.0, float(max_block_n) / 2.0))
    min_p = max(2.0, min(float(min_period), max_p / 2.0))
    periods_grid = np.geomspace(min_p, max_p, max(4, int(num_scales)))

    fourier_factor = (4.0 * math.pi) / (omega0 + math.sqrt(2.0 + omega0 * omega0))
    scales = periods_grid / fourier_factor
    n_scales = len(scales)

    power_blocks: list[np.ndarray] = []
    coi_blocks: list[np.ndarray] = []
    global_power = np.zeros(n_scales, dtype=float)
    expected_white = np.zeros(n_scales, dtype=float)
    total_n_a = np.zeros(n_scales, dtype=float)

    for arr in seg_arrays:
        nb = len(arr)
        xb_norm = (arr - mean_x) / std_x
        n_pad = int(2 ** math.ceil(math.log2(max(2, nb))))
        x_pad = np.zeros(n_pad, dtype=float)
        x_pad[:nb] = xb_norm
        x_fft = np.fft.fft(x_pad)
        freqs = 2.0 * math.pi * np.fft.fftfreq(n_pad, d=1.0)
        pos_mask = freqs > 0

        p_block = np.zeros((n_scales, nb), dtype=float)
        for idx, s in enumerate(scales):
            norm_const = math.sqrt((2.0 * math.pi * s) / 1.0) * (math.pi ** -0.25)
            daughter = np.zeros(n_pad, dtype=float)
            daughter[pos_mask] = norm_const * np.exp(-0.5 * ((s * freqs[pos_mask] - omega0) ** 2))
            w_n = np.fft.ifft(x_fft * daughter)[:nb]
            p_vals = np.abs(w_n) ** 2
            p_block[idx, :] = p_vals
            expected_white[idx] += (nb / float(n)) * float(np.sum(daughter ** 2) / n_pad)
            total_n_a[idx] += max(1.0, float(nb) - 2.0 * math.sqrt(2.0) * s)

        power_blocks.append(p_block)
        global_power += (nb / float(n)) * np.mean(p_block, axis=1)
        coi_edge = np.minimum(np.arange(nb) + 1.0, nb - np.arange(nb))
        coi_blocks.append(coi_edge * fourier_factor / math.sqrt(2.0))

    power_matrix = np.hstack(power_blocks)
    coi = np.concatenate(coi_blocks)

    # Effective independent scales across log-scale span (Torrence & Compo Morlet decorrelation dj0=0.45)
    log_span = math.log2(max(scales[-1], scales[0] * 1.0001) / scales[0]) if n_scales > 1 else 0.0
    m_eff = min(float(n_scales), max(1.0, 1.0 + log_span / 0.45))
    alpha_scale = 1.0 - (1.0 - 0.05) ** (1.0 / m_eff)

    gamma = 2.32
    signif_95 = np.zeros(n_scales, dtype=float)
    scale_p_values = np.zeros(n_scales, dtype=float)
    for idx, s in enumerate(scales):
        dof = max(2.0, 2.0 * math.sqrt(1.0 + (total_n_a[idx] / (gamma * s)) ** 2))
        null_mean = max(1e-12, float(expected_white[idx]))
        signif_95[idx] = float(null_mean * stats.chi2.ppf(1.0 - alpha_scale, df=dof) / dof)
        scale_p_values[idx] = float(stats.chi2.sf((global_power[idx] / null_mean) * dof, df=dof))

    peak_idx = int(np.argmax(global_power))
    dominant_period = float(periods_grid[peak_idx])
    peak_power = float(global_power[peak_idx])
    significant_mask = global_power > signif_95
    significant_periods = [round(float(periods_grid[i]), 2) for i in np.where(significant_mask)[0]]
    min_scale_p = float(np.min(scale_p_values))
    global_p_value = min(1.0, max(0.0, float(1.0 - (1.0 - min_scale_p) ** m_eff)))

    gap_note = (
        f" Transform evaluated cleanly across {len(seg_arrays)} isolated contiguous segment(s) without bridging gap boundaries."
        if has_breaks
        else ""
    )
    if significant_periods:
        interp = (
            f"Peak normalized power = {peak_power:.3f} at period {dominant_period:.1f} rounds "
            f"(FWER p = {global_p_value:.4f}). "
            f"{len(significant_periods)} scale band(s) exceed calibrated 95% white-noise threshold.{gap_note}"
        )
    else:
        interp = (
            f"Peak normalized power = {peak_power:.3f} at period {dominant_period:.1f} rounds "
            f"(FWER p = {global_p_value:.4f}). "
            f"Global wavelet spectrum remains below calibrated 95% white-noise threshold.{gap_note}"
        )

    return {
        "n": int(n),
        "metric": metric,
        "fourier_periods": [round(float(p), 3) for p in periods_grid],
        "scales": [round(float(s), 3) for s in scales],
        "power_matrix": np.round(power_matrix, 4).tolist(),
        "global_power": [round(float(v), 4) for v in global_power],
        "global_signif_95": [round(float(v), 4) for v in signif_95],
        "global_p_value": round(global_p_value, 6),
        "effective_independent_scales": round(m_eff, 2),
        "dominant_period": round(dominant_period, 3),
        "peak_power": round(peak_power, 4),
        "significant_periods": significant_periods,
        "coi": [round(float(c), 3) for c in coi],
        "has_contiguity_breaks": has_breaks,
        "contiguous_segments": contiguous_segments,
        "interpretation": interp,
    }
