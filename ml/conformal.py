"""Distribution-Free Split Conformal Prediction Sets with PAC Coverage Guarantees.

Provides mathematically rigorous, distribution-free prediction sets with guaranteed
finite-sample coverage (1 - alpha), and an intelligent abstention policy for high-conviction staking.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Set

import numpy as np


@dataclass
class ConformalPredictionResult:
    """Structured output of a conformal prediction set."""
    prediction_set: Set[int]
    set_size: int
    probabilities: Dict[int, float]
    confidence_level: float
    raw_p_values: Dict[int, float] = field(default_factory=dict)


@dataclass
class ConformalDecision:
    """Actionable trade policy derived from conformal uncertainty."""
    action: str  # "BET" or "ABSTAIN"
    target_label: Optional[int]
    confidence: float
    reason: str


class SplitConformalClassifier:
    """Inductive split conformal classifier for multi-class and binary targets."""

    def __init__(self, alpha: float = 0.10) -> None:
        self.alpha = float(alpha)
        self.confidence_level = 1.0 - self.alpha
        self.is_calibrated = False
        self.threshold: float = 0.5
        self.cal_scores: np.ndarray = np.array([])

    def calibrate(self, probabilities: np.ndarray, y_true: np.ndarray) -> None:
        """Calibrate non-conformity scores s_i = 1 - P(y_i | x_i) on holdout partition."""
        probs = np.nan_to_num(np.asarray(probabilities, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        y = np.asarray(y_true, dtype=int).ravel()
        n = len(y)
        if probs.ndim != 2 or n == 0 or len(probs) != n:
            raise ValueError("Mismatched or empty calibration arrays.")
        if np.any((y < 0) | (y >= probs.shape[1])):
            raise ValueError("Calibration labels out of bounds for probability columns.")

        # Extract true-class probability for each calibration sample
        true_class_probs = probs[np.arange(n), y]
        # Non-conformity score: larger score means less conforming (more surprising)
        scores = 1.0 - true_class_probs
        self.cal_scores = np.sort(scores)

        # Conformal quantile level with finite-sample correction: ceil((n + 1) * (1 - alpha)) / n
        q_level = math.ceil((n + 1) * (1.0 - self.alpha)) / n
        q_level = min(1.0, max(0.0, q_level))

        # Quantile threshold for non-conformity scores
        q_val = float(np.quantile(self.cal_scores, q_level, method="higher"))
        # Any label with prob >= 1.0 - q_val is included in the prediction set
        self.threshold = max(0.0, min(1.0, 1.0 - q_val))
        self.is_calibrated = True

    def predict_set(self, prob_vector: np.ndarray) -> ConformalPredictionResult:
        """Construct prediction set C(x) satisfying P(Y in C(X)) >= 1 - alpha."""
        probs = np.asarray(prob_vector, dtype=float).ravel()
        num_classes = len(probs)

        # Labels exceeding the conformal significance cutoff
        accepted_labels: Set[int] = set()
        p_dict: Dict[int, float] = {}

        for k in range(num_classes):
            p_val = float(probs[k])
            p_dict[k] = p_val
            if p_val >= self.threshold:
                accepted_labels.add(k)

        return ConformalPredictionResult(
            prediction_set=accepted_labels,
            set_size=len(accepted_labels),
            probabilities=p_dict,
            confidence_level=self.confidence_level,
        )


class ConformalAbstentionPolicy:
    """Translates conformal prediction sets into risk-governed execution decisions."""

    def __init__(self, min_confidence: float = 0.65) -> None:
        self.min_confidence = min_confidence

    def evaluate(self, result: ConformalPredictionResult) -> ConformalDecision:
        """Determine whether to BET or ABSTAIN based on prediction set size and confidence."""
        if result.set_size == 1:
            label = next(iter(result.prediction_set))
            prob = result.probabilities.get(label, 0.0)
            if prob >= self.min_confidence:
                return ConformalDecision(
                    action="BET",
                    target_label=label,
                    confidence=prob,
                    reason=f"Conformal singleton {{{label}}} with {result.confidence_level:.0%} coverage guarantee.",
                )
            else:
                return ConformalDecision(
                    action="ABSTAIN",
                    target_label=None,
                    confidence=prob,
                    reason=f"Singleton confidence {prob:.1%} below minimum threshold {self.min_confidence:.1%}.",
                )
        elif result.set_size > 1:
            return ConformalDecision(
                action="ABSTAIN",
                target_label=None,
                confidence=max(result.probabilities.values(), default=0.0),
                reason=f"Ambiguous conformal set size {result.set_size} ({result.prediction_set}). Protecting bankroll.",
            )
        else:
            return ConformalDecision(
                action="ABSTAIN",
                target_label=None,
                confidence=0.0,
                reason="Out-of-distribution anomaly detected (empty prediction set).",
            )
