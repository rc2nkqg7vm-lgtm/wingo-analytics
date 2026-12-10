import time
import pytest
import torch
from analytics.gpu_models import _DualBranchSeqHybridNet, TensorMarkov5D
from ml.kan_ode import KAN_ODE_MultiTaskModel

def test_deep_ensemble_parameter_count():
    # 1. Dual Branch Hybrid Net with hidden_dim=256, depth=4
    tab_dim = 75
    seq_channels = 8
    hidden_dim = 256
    depth = 4
    num_heads = 4
    net = _DualBranchSeqHybridNet(
        tab_dim=tab_dim,
        seq_channels=seq_channels,
        hidden_dim=hidden_dim,
        depth=depth,
        num_heads=num_heads,
    )
    p_net = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"\n_DualBranchSeqHybridNet parameters: {p_net:,}")

    # 2. Chebyshev KAN + Neural ODE
    kan_ode = KAN_ODE_MultiTaskModel(in_features=64, hidden_dim=128, degree=5)
    p_kan = sum(p.numel() for p in kan_ode.parameters() if p.requires_grad)
    print(f"KAN_ODE_MultiTaskModel parameters: {p_kan:,}")

    # 3. 5D Tensor Markov
    tm5d = TensorMarkov5D(prefer_gpu=False)
    p_tm = tm5d.parameter_count
    print(f"TensorMarkov5D parameters: {p_tm:,}")

    total_ensemble_params = p_net + p_kan + p_tm
    print(f"Total Deep Stack Parameters: {total_ensemble_params:,}")

    assert p_net >= 3_000_000, f"Expected HybridNet >= 3M parameters, got {p_net}"
    assert total_ensemble_params >= 3_500_000, f"Expected total >= 3.5M parameters, got {total_ensemble_params}"

@pytest.mark.benchmark
def test_cuda_forward_latency():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = _DualBranchSeqHybridNet(
        tab_dim=75,
        seq_channels=8,
        hidden_dim=256,
        depth=4,
        num_heads=4,
    ).to(device)
    net.eval()

    batch_size = 1
    x_tab = torch.randn(batch_size, 75, device=device)
    x_seq = torch.randn(batch_size, 20, 8, device=device)

    # Warmup
    with torch.no_grad():
        for _ in range(5):
            _ = net(x_tab, x_seq)
        if device.type == "cuda":
            torch.cuda.synchronize()

    # Timing
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(10):
            _ = net(x_tab, x_seq)
        if device.type == "cuda":
            torch.cuda.synchronize()
    avg_latency_ms = ((time.perf_counter() - t0) / 10.0) * 1000.0
    print(f"\nAverage forward latency on {device}: {avg_latency_ms:.2f} ms")

    budget_ms = 50.0 if device.type == "cuda" else 600.0
    assert avg_latency_ms < budget_ms, f"Forward latency too high on {device}: {avg_latency_ms:.2f} ms"
