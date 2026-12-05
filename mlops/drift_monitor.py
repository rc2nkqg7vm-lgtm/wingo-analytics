"""Data, Feature, Calibration & Performance Drift Monitor with Gated Retraining Triggers."""

from __future__ import annotations

from datetime import datetime, timezone
import threading
import time
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import stats

from analytics.research_audit import compute_expected_calibration_error


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index comparing baseline vs recent numeric array."""
    e = np.asarray(expected, dtype=float)
    a = np.asarray(actual, dtype=float)
    e = e[np.isfinite(e)]
    a = a[np.isfinite(a)]
    if len(e) < 10 or len(a) < 10:
        return 0.0
    quantiles = np.linspace(0.0, 100.0, bins + 1)
    edges = np.unique(np.percentile(e, quantiles))
    if len(edges) < 3:
        e_min, e_max = float(np.min(e)), float(np.max(e))
        if e_max <= e_min:
            return 0.0
        edges = np.linspace(e_min - 0.5, e_max + 0.5, max(3, bins) + 1)
    edges[0] = -np.inf
    edges[-1] = np.inf
    e_counts, _ = np.histogram(e, bins=edges)
    a_counts, _ = np.histogram(a, bins=edges)
    e_pct = np.clip(e_counts / max(1, len(e)), 1e-4, 1.0)
    a_pct = np.clip(a_counts / max(1, len(a)), 1e-4, 1.0)
    psi = float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))
    return round(max(0.0, psi), 5)


class DriftMonitor:
    """Monitors distributional/calibration drift and gates retraining via cooldowns."""

    def __init__(
        self,
        *,
        psi_threshold: float = 0.20,
        ks_alpha: float = 0.01,
        ece_threshold: float = 0.12,
        retrain_cooldown_seconds: float = 600.0,
    ) -> None:
        self.psi_threshold = float(psi_threshold)
        self.ks_alpha = float(ks_alpha)
        self.ece_threshold = float(ece_threshold)
        self.retrain_cooldown_seconds = max(30.0, float(retrain_cooldown_seconds))
        self._lock = threading.Lock()
        self._last_retrain_mono: Optional[float] = None
        self._history: list[dict[str, Any]] = []

    def assess_dataframe_drift(
        self,
        baseline_df: pd.DataFrame,
        recent_df: pd.DataFrame,
        *,
        y_true: Optional[np.ndarray] = None,
        y_probs: Optional[np.ndarray] = None,
    ) -> dict[str, Any]:
        """Evaluate input/label distribution drift and optional calibration drift."""
        b_nums = baseline_df["number"].dropna().to_numpy(dtype=float) if "number" in baseline_df.columns else np.array([])
        r_nums = recent_df["number"].dropna().to_numpy(dtype=float) if "number" in recent_df.columns else np.array([])

        psi_num = compute_psi(b_nums, r_nums, bins=10)
        if len(b_nums) >= 15 and len(r_nums) >= 15:
            ks_stat, ks_p = stats.ks_2samp(b_nums, r_nums)
        else:
            ks_stat, ks_p = 0.0, 1.0

        ece_recent = (
            compute_expected_calibration_error(y_true, y_probs)
            if (y_true is not None and y_probs is not None and len(y_true) >= 15)
            else 0.0
        )

        reasons: list[str] = []
        if psi_num >= self.psi_threshold:
            reasons.append(f"Digit PSI={psi_num:.3f} >= {self.psi_threshold}")
        if ks_p < self.ks_alpha and len(r_nums) >= 30:
            reasons.append(f"KS shift p={ks_p:.4f} < {self.ks_alpha}")
        if ece_recent > self.ece_threshold:
            reasons.append(f"Calibration ECE={ece_recent:.3f} > {self.ece_threshold}")

        drift_detected = len(reasons) > 0
        now_m = time.monotonic()
        with self._lock:
            cooldown_rem = (
                0.0
                if self._last_retrain_mono is None
                else max(0.0, self.retrain_cooldown_seconds - (now_m - self._last_retrain_mono))
            )
            trigger_retrain = drift_detected and cooldown_rem <= 0.0
            if trigger_retrain:
                self._last_retrain_mono = now_m
            snap = {
                "checked_at_utc": datetime.now(timezone.utc).isoformat(),
                "baseline_n": int(len(b_nums)),
                "recent_n": int(len(r_nums)),
                "psi_digit": psi_num,
                "ks_stat": round(float(ks_stat), 4),
                "ks_p_value": round(float(ks_p), 5),
                "ece_recent": ece_recent,
                "drift_detected": drift_detected,
                "reasons": reasons,
                "trigger_retrain": trigger_retrain,
                "cooldown_remaining_s": round(cooldown_rem, 1),
            }
            self._history.append(snap)
            self._history = self._history[-100:]
            return snap

    def get_history(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._history[-max(1, int(limit)) :])
