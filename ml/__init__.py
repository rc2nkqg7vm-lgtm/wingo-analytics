"""Modular Machine Learning & Deep Learning Package (18 Independently Testable Families)."""

from __future__ import annotations

from ml.anomaly import build_anomaly_model
from ml.classical import build_classical_model
from ml.deep_models import build_deep_model
from ml.features import FEATURE_LABELS_HUMAN, build_causal_feature_matrix
from ml.registry_models import (
    FAST_CORE_FAMILIES,
    MODEL_CATALOG,
    ModelFamilySpec,
    build_model_by_family,
    compute_permutation_drivers,
    list_model_families,
    run_unified_model_benchmark,
)

__all__ = [
    "FAST_CORE_FAMILIES",
    "FEATURE_LABELS_HUMAN",
    "MODEL_CATALOG",
    "ModelFamilySpec",
    "build_anomaly_model",
    "build_causal_feature_matrix",
    "build_classical_model",
    "build_deep_model",
    "build_model_by_family",
    "compute_permutation_drivers",
    "list_model_families",
    "run_unified_model_benchmark",
]
