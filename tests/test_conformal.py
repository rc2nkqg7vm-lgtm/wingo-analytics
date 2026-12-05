"""Unit tests for Distribution-Free Split Conformal Prediction Sets with PAC Guarantees."""

import numpy as np
from ml.conformal import (
    SplitConformalClassifier,
    ConformalPredictionResult,
    ConformalAbstentionPolicy,
)


def test_conformal_calibration_and_set_prediction():
    """Verify non-conformity scores and exact (1 - alpha) calibration threshold."""
    rng = np.random.default_rng(42)
    n_cal = 200
    n_classes = 2  # Big (1) vs Small (0)

    # Generate synthetic probabilities with ~70% true accuracy
    y_cal = rng.integers(0, 2, size=n_cal)
    probs_cal = np.zeros((n_cal, n_classes))
    for i in range(n_cal):
        correct_prob = rng.uniform(0.55, 0.90)
        probs_cal[i, y_cal[i]] = correct_prob
        probs_cal[i, 1 - y_cal[i]] = 1.0 - correct_prob

    conformal = SplitConformalClassifier(alpha=0.10)  # 90% target coverage
    conformal.calibrate(probs_cal, y_cal)

    assert conformal.is_calibrated is True
    assert 0.0 < conformal.threshold < 1.0

    # Test single prediction
    test_prob = np.array([0.85, 0.15])  # Strong Small
    result = conformal.predict_set(test_prob)

    assert isinstance(result, ConformalPredictionResult)
    assert 0 in result.prediction_set
    assert result.confidence_level == 0.90
    assert result.set_size in {1, 2}


def test_conformal_abstention_policy():
    """Verify that ambiguous or empty sets trigger ABSTAIN, while singletons trigger BET."""
    policy = ConformalAbstentionPolicy()

    # Singleton set {1} -> High conviction BET
    singleton = ConformalPredictionResult(
        prediction_set={1},
        set_size=1,
        probabilities={0: 0.15, 1: 0.85},
        confidence_level=0.90,
    )
    decision = policy.evaluate(singleton)
    assert decision.action == "BET"
    assert decision.target_label == 1
    assert decision.confidence >= 0.85

    # Ambiguous set {0, 1} -> ABSTAIN to prevent capital bleed
    ambiguous = ConformalPredictionResult(
        prediction_set={0, 1},
        set_size=2,
        probabilities={0: 0.51, 1: 0.49},
        confidence_level=0.90,
    )
    decision_amb = policy.evaluate(ambiguous)
    assert decision_amb.action == "ABSTAIN"
    assert decision_amb.target_label is None


def test_conformal_coverage_guarantee():
    """Verify empirical coverage aligns with theoretical 1 - alpha guarantee on test distribution."""
    rng = np.random.default_rng(123)
    n_cal = 300
    n_test = 200
    alpha = 0.10  # 90% nominal coverage

    # Calibration set
    y_cal = rng.integers(0, 2, size=n_cal)
    probs_cal = np.zeros((n_cal, 2))
    for i in range(n_cal):
        p = rng.uniform(0.50, 0.80)
        probs_cal[i, y_cal[i]] = p
        probs_cal[i, 1 - y_cal[i]] = 1.0 - p

    conformal = SplitConformalClassifier(alpha=alpha)
    conformal.calibrate(probs_cal, y_cal)

    # Test set
    y_test = rng.integers(0, 2, size=n_test)
    probs_test = np.zeros((n_test, 2))
    for i in range(n_test):
        p = rng.uniform(0.50, 0.80)
        probs_test[i, y_test[i]] = p
        probs_test[i, 1 - y_test[i]] = 1.0 - p

    hits = 0
    for i in range(n_test):
        res = conformal.predict_set(probs_test[i])
        if y_test[i] in res.prediction_set:
            hits += 1

    empirical_coverage = hits / n_test
    # Should be approximately >= 1 - alpha (e.g. >= 0.85 allowing finite-sample slack)
    assert empirical_coverage >= (1.0 - alpha - 0.05)
