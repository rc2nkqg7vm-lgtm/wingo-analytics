"""Tests for analytics/probability.py."""

from __future__ import annotations

import math

import numpy as np

from analytics.probability import bayesian_posterior_mean, entropy, wilson_interval


class TestWilsonInterval:
    """Wilson score interval checks."""

    def test_wilson_interval_contains_true_p(self) -> None:
        """With 50 successes in 100 trials the 95% CI should contain 0.5."""
        low, high = wilson_interval(successes=50, trials=100)
        assert low < 0.5 < high, (
            f"95% Wilson CI [{low:.4f}, {high:.4f}] does not contain 0.5"
        )

    def test_wilson_zero_trials(self) -> None:
        """Zero trials must return NaN bounds."""
        low, high = wilson_interval(successes=0, trials=0)
        assert math.isnan(low), f"Expected NaN for lower bound, got {low}"
        assert math.isnan(high), f"Expected NaN for upper bound, got {high}"


class TestEntropy:
    """Shannon entropy checks."""

    def test_entropy_uniform_is_maximum(self) -> None:
        """A uniform distribution over 10 outcomes should have entropy ≈ log₂(10)."""
        probs = np.ones(10) / 10
        h = entropy(probs)
        expected = math.log2(10)
        assert abs(h - expected) < 1e-9, (
            f"Entropy {h:.6f} is not close to log₂(10)={expected:.6f}"
        )


class TestBayesianPosterior:
    """Beta-Binomial posterior checks."""

    def test_bayesian_posterior_with_flat_prior(self) -> None:
        """With a flat Beta(1,1) prior the posterior mean = (s+1)/(n+2)."""
        successes, trials = 30, 100
        result = bayesian_posterior_mean(successes, trials, prior_alpha=1.0, prior_beta=1.0)
        expected = (successes + 1) / (trials + 2)
        assert abs(result - expected) < 1e-12, (
            f"Posterior mean {result} ≠ expected {expected}"
        )
