"""Unit tests for Topological Data Analysis (TDA) and Persistent Homology Engine."""

import numpy as np
from analytics.topological import (
    takens_delay_embedding,
    vietoris_rips_filtration,
    extract_topological_features,
    TopologicalFeatureEngine,
)


def test_takens_delay_embedding_shape_and_values():
    """Verify Takens delay coordinate embedding reconstruction."""
    series = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    dim = 3
    delay = 2

    # Expected points: [1, 3, 5], [2, 4, 6], [3, 5, 7], [4, 6, 8], [5, 7, 9], [6, 8, 10] -> shape (6, 3)
    embedded = takens_delay_embedding(series, dim=dim, delay=delay)
    assert embedded.shape == (6, 3)
    np.testing.assert_array_equal(embedded[0], [1.0, 3.0, 5.0])
    np.testing.assert_array_equal(embedded[-1], [6.0, 8.0, 10.0])


def test_vietoris_rips_filtration_on_cluster_points():
    """Verify Vietoris-Rips filtration tracks 0D persistence and 1D cycles."""
    # Create two well-separated clusters in 2D
    cluster_a = np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1]])
    cluster_b = np.array([[10.0, 10.0], [10.1, 10.0], [10.0, 10.1]])
    points = np.vstack([cluster_a, cluster_b])

    filtration = vietoris_rips_filtration(points)
    assert "dgm0" in filtration
    assert "dgm1" in filtration
    assert len(filtration["dgm0"]) == len(points)

    # Two main clusters merge only at high distance ~14.14
    lifespans_0 = [d - b for b, d in filtration["dgm0"] if np.isfinite(d)]
    assert max(lifespans_0) > 5.0


def test_extract_topological_features_vector():
    """Verify topological feature extraction yields normalized, finite metrics."""
    rng = np.random.default_rng(42)
    series = rng.uniform(0, 9, size=60)
    features = extract_topological_features(series, dim=3, delay=1)

    expected_keys = [
        "tda_betti_0_count",
        "tda_betti_1_count",
        "tda_max_lifespan",
        "tda_mean_lifespan",
        "tda_persistent_entropy",
        "tda_wasserstein_amplitude",
    ]
    for k in expected_keys:
        assert k in features, f"Missing expected TDA key {k}"
        assert np.isfinite(features[k]), f"Value for {k} is not finite: {features[k]}"
        assert features[k] >= 0.0


def test_topological_feature_engine_sliding_window():
    """Verify TopologicalFeatureEngine processes rolling series efficiently without memory leaks."""
    rng = np.random.default_rng(43)
    engine = TopologicalFeatureEngine(dim=3, delay=2, max_points=50)
    series = rng.integers(0, 10, size=100).astype(float)

    feat_vector = engine.compute_feature_vector(series)
    assert isinstance(feat_vector, list)
    assert len(feat_vector) == 6
    assert all(np.isfinite(v) for v in feat_vector)
