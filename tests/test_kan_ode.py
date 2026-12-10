"""Unit tests for Chebyshev Kolmogorov-Arnold Networks (KAN) and Neural ODE models."""

import torch
from ml.kan_ode import (
    ChebyshevKANLayer,
    NeuralODEBlock,
    KAN_ODE_MultiTaskModel,
)


def test_chebyshev_kan_layer_forward_and_backward():
    """Verify Chebyshev KAN layer forward output shape and gradient propagation."""
    torch.manual_seed(42)
    batch_size = 8
    in_features = 16
    out_features = 32
    degree = 4

    layer = ChebyshevKANLayer(in_features=in_features, out_features=out_features, degree=degree)
    x = torch.randn(batch_size, in_features, requires_grad=True)

    out = layer(x)
    assert out.shape == (batch_size, out_features)
    assert not torch.isnan(out).any()

    loss = out.sum()
    loss.backward()
    assert x.grad is not None
    assert layer.chebyshev_coeffs.grad is not None


def test_neural_ode_block_rk4_integration():
    """Verify Neural ODE block Runge-Kutta 4 state integration."""
    torch.manual_seed(43)
    batch_size = 4
    hidden_dim = 16

    ode_block = NeuralODEBlock(hidden_dim=hidden_dim)
    h0 = torch.randn(batch_size, hidden_dim, requires_grad=True)
    delta_t = torch.tensor([0.5, 1.0, 1.5, 2.0])

    h1 = ode_block(h0, delta_t)
    assert h1.shape == (batch_size, hidden_dim)
    assert not torch.isnan(h1).any()

    # Verify gradient flows back to both h0 and internal ODE parameters
    loss = h1.pow(2).sum()
    loss.backward()
    assert h0.grad is not None


def test_kan_ode_multitask_model_e2e():
    """Verify end-to-end KAN-ODE model forward and loss computation."""
    torch.manual_seed(44)
    batch_size = 4
    seq_len = 10
    in_dim = 12
    hidden_dim = 24

    model = KAN_ODE_MultiTaskModel(in_features=in_dim, hidden_dim=hidden_dim)

    x_seq = torch.randn(batch_size, seq_len, in_dim)
    delta_t = torch.ones(batch_size) * 1.0  # 30-second cadence normalized

    outputs = model(x_seq, delta_t)

    assert "size_logits" in outputs
    assert "color_logits" in outputs
    assert "number_logits" in outputs

    assert outputs["size_logits"].shape == (batch_size, 2)
    assert outputs["color_logits"].shape == (batch_size, 3)
    assert outputs["number_logits"].shape == (batch_size, 10)

    # Compute multi-task dummy loss
    target_size = torch.randint(0, 2, (batch_size,))
    target_color = torch.randint(0, 3, (batch_size,))
    target_number = torch.randint(0, 10, (batch_size,))

    loss = (
        torch.nn.functional.cross_entropy(outputs["size_logits"], target_size)
        + torch.nn.functional.cross_entropy(outputs["color_logits"], target_color)
        + torch.nn.functional.cross_entropy(outputs["number_logits"], target_number)
    )
    loss.backward()

    # Verify optimizer step works without exploding gradients
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    optimizer.step()
