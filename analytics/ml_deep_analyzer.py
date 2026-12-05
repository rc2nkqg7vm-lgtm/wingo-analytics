"""Deep ML Evaluation & Retrospective Out-of-Sample Research Analyzer.

Strictly retrospective chronological out-of-sample evaluation across multiple ML/DL
model families, calibration diagnostics, conformal coverage, N_eff independence
analysis, and leakage/confidence auditing against Random Walk Null baselines.
"""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd

from analytics.ml_tiers import normalize_ml_scale_tier
from ml.features import FEATURE_LABELS_HUMAN, build_causal_feature_matrix
from ml.registry_models import FAST_CORE_FAMILIES, MODEL_CATALOG, run_unified_model_benchmark

__all__ = [
    "FEATURE_LABELS_HUMAN",
    "build_causal_feature_matrix",
    "run_deep_ml_evaluation_analysis",
]


def run_deep_ml_evaluation_analysis(
    df: pd.DataFrame,
    *,
    scale_tier: str = "standard",
    fast_mode: bool = False,
    families: Optional[list[str]] = None,
    train_fraction: float = 0.70,
    calibration_method: str = "temperature",
    prefer_gpu: bool = True,
) -> dict[str, Any]:
    """Run purged chronological out-of-sample benchmark cleanly without future gambling leakage."""
    tier = normalize_ml_scale_tier("fast" if fast_mode else scale_tier)
    if families is not None:
        selected = list(families)
    elif tier == "fast":
        selected = list(FAST_CORE_FAMILIES)
    else:
        selected = list(MODEL_CATALOG.keys())

    # Inject tier epochs cleanly for all deep PyTorch models without bloating 4 GiB VRAM
    tier_epochs = 6 if tier == "fast" else (10 if tier == "standard" else 16)
    hp_by_family = {
        fid: {"epochs": tier_epochs}
        for fid in selected
        if str(fid).startswith("deep_")
    }
    res = run_unified_model_benchmark(
        df,
        families=selected,
        train_fraction=train_fraction,
        purge_gap=5,
        calibration_method=calibration_method,
        prefer_gpu=prefer_gpu,
        hyperparams_by_family=hp_by_family,
    )
    if res.get("status") != "completed":
        return res

    # Reformat keys to preserve familiar research report consumers alongside new unified schema
    res["scale_tier"] = tier
    res["model_comparison_rows"] = res["models"]
    res["independence_analysis"] = res["independence"]
    res["anomaly_audit"] = res["anomalies"]
    return res
