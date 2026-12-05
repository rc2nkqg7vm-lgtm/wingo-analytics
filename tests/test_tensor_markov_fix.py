"""Unit tests for TensorMarkov5D array/scalar compatibility and GPU tensor transitions."""

import numpy as np
from analytics.gpu_models import TensorMarkov5D


def test_tensor_markov_scalar_and_array_inference():
    tm = TensorMarkov5D(prefer_gpu=False)
    # Train on small sequence
    history = [1, 2, 3, 7, 8, 9, 0, 5, 6, 2, 4, 7, 8, 5, 3, 2, 9, 8]
    tm.fit_sequence(history)

    # 1. Test scalar call
    h_scalar = tm.predict_horizon(current_digit=8, steps=5)
    assert len(h_scalar) == 5
    assert "prob_big" in h_scalar[0]
    assert "prob_small" in h_scalar[0]
    assert 0.0 <= h_scalar[0]["prob_big"] <= 1.0

    # 2. Test 1D NumPy array call (which previously crashed with TypeError)
    arr = np.array(history)
    h_arr = tm.predict_horizon(arr, steps=5)
    assert len(h_arr) == 5
    assert "digit_probs" in h_arr[0]
    assert len(h_arr[0]["digit_probs"]) == 10
    assert abs(sum(h_arr[0]["digit_probs"]) - 1.0) < 1e-3

    # 3. Test list input
    h_list = tm.predict_horizon(history, steps=3)
    assert len(h_list) == 3

    # 4. Test empty array
    h_empty = tm.predict_horizon(np.array([]), steps=2)
    assert len(h_empty) == 2


def test_tensor_markov_unfitted_returns_uniform():
    tm = TensorMarkov5D(prefer_gpu=False)
    h = tm.predict_horizon(5, steps=3)
    assert len(h) == 3
    assert h[0]["prob_big"] == 0.5
    assert h[0]["prob_small"] == 0.5
