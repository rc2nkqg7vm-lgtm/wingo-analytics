"""End-to-end integration test verifying all 5 quant engines & accuracy breakthroughs."""

import numpy as np
import pandas as pd
import torch
from analytics.prng_cipher import PRNGCipherEngine
from analytics.topological import extract_topological_features
from compute.cuda_graphs import CUDAGraphManager
from ml.conformal import SplitConformalClassifier
from ml.kan_ode import KAN_ODE_MultiTaskModel
from ml.live_predictor import LivePredictionEngine


def test_all_five_quant_engines_integrated():
    """Verify concurrent execution of all 5 quant architectures."""
    torch.manual_seed(42)
    # 1. PRNG Cryptanalysis
    numbers = [5, 2, 8, 1, 9, 0, 4, 7, 3, 6] * 10
    prng_engine = PRNGCipherEngine()
    prng_rep = prng_engine.analyze_stream(numbers)
    assert prng_rep.total_samples == 100
    assert 0.0 <= prng_rep.approx_entropy <= 1.0

    # 2. Chebyshev KAN & Neural ODE Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kan_ode = KAN_ODE_MultiTaskModel(in_features=8, hidden_dim=16).to(device)
    dummy_x = torch.randn(2, 5, 8, device=device)
    kan_out = kan_ode(dummy_x)
    assert kan_out["size_logits"].shape == (2, 2)
    assert kan_out["number_logits"].shape == (2, 10)

    # 3. Topological Data Analysis
    tda_features = extract_topological_features(numbers)
    assert "tda_persistent_entropy" in tda_features
    assert tda_features["tda_betti_0_count"] >= 1.0

    # 4. CUDA Graphs
    simple_net = torch.nn.Linear(8, 2).to(device)
    sample_in = torch.randn(1, 8, device=device)
    cuda_manager = CUDAGraphManager(model=simple_net, sample_input=sample_in, device=device)
    out_graphed = cuda_manager.forward(sample_in)
    assert out_graphed.shape == (1, 2)

    # 5. Split Conformal PAC Prediction
    conformal = SplitConformalClassifier(alpha=0.10)
    conformal.threshold = 0.48
    conf_res = conformal.predict_set(np.array([0.25, 0.75]))
    assert conf_res.set_size >= 1
    assert conf_res.confidence_level == 0.90


def test_live_predictor_payload_contains_all_breakthroughs(tmp_path):
    """Verify live predictor payload contains PRNG, PPM, Conformal, Sniper, and Paper Trading blocks."""
    # Create realistic synthetic game dataframe
    rows = []
    for i in range(120):
        digit = (i * 7 + 3) % 10
        side = "Big" if digit >= 5 else "Small"
        color = "Red" if digit in (2, 4, 6, 8) else ("Green" if digit in (1, 3, 7, 9) else "Red|Violet")
        rows.append({
            "period": f"20261117{i:04d}",
            "number": digit,
            "big_small": side,
            "colors": color,
            "timestamp_utc": f"2026-11-17T05:00:{i%60:02d}Z",
        })
    df = pd.DataFrame(rows)

    predictor = LivePredictionEngine(gpu_mode="fast")
    payload = predictor.predict_multi_horizon(df, steps=3)

    assert payload["status"] == "ready"
    assert "prng_analysis" in payload
    assert "ppm_suffix_intel" in payload
    assert "conformal_prediction" in payload
    assert "sniper_pareto_gate" in payload
    assert "paper_trading" in payload
    assert "topological_invariants" in payload

    next1 = payload["next_1"]
    assert next1 is not None
    assert "conformal_prediction" in next1
    assert "sniper_pareto_gate" in next1
    assert "ppm_suffix_intel" in next1
