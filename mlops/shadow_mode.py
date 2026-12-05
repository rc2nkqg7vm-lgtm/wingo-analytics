"""Passive Shadow-Mode Evaluation Engine (Strictly Historical / Non-Actionable)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from analytics.research_audit import compute_extended_binary_metrics
from ml.features import build_causal_feature_matrix


class ShadowEvaluator:
    """Evaluates Candidate/Shadow estimators passively against Champion on finalized draws.

    Strictly compares historical calibration & error residuals without emitting
    actionable gambling predictions or disrupting primary analytics state.
    """

    def evaluate_shadow_pair(
        self,
        df_historical: pd.DataFrame,
        *,
        champion_model: Any,
        shadow_model: Any,
        champion_name: str = "champion",
        shadow_name: str = "shadow",
    ) -> dict[str, Any]:
        X, y_bs, _, _, _ = build_causal_feature_matrix(df_historical)
        if len(X) < 30:
            return {"status": "insufficient_data", "n": int(len(X))}

        X_np = X.to_numpy(dtype=np.float32)
        y_np = y_bs.to_numpy(dtype=np.int64)
        seq_win = X.attrs.get("seq_windows")

        def _predict_probs(model: Any) -> np.ndarray:
            if seq_win is not None:
                try:
                    return np.asarray(model.predict_proba(X_np, X_seq=seq_win), dtype=float)[:, 1]
                except TypeError:
                    pass
            return np.asarray(model.predict_proba(X_np), dtype=float)[:, 1]

        p_champ = _predict_probs(champion_model)
        p_shadow = _predict_probs(shadow_model)

        m_champ = compute_extended_binary_metrics(y_np, p_champ)
        m_shadow = compute_extended_binary_metrics(y_np, p_shadow)
        mean_abs_disagreement = float(np.mean(np.abs(p_champ - p_shadow)))

        return {
            "status": "completed",
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            "n_samples": int(len(y_np)),
            "champion_name": champion_name,
            "shadow_name": shadow_name,
            "champion_metrics": m_champ,
            "shadow_metrics": m_shadow,
            "mean_prob_disagreement": round(mean_abs_disagreement, 5),
            "brier_delta_champ_minus_shadow": round(float(m_champ["brier"] - m_shadow["brier"]), 5),
        }
