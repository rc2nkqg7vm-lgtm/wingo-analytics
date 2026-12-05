"""Kolmogorov-Arnold Network (KAN) and Continuous-Depth Neural ODE Architecture.

Features:
- Chebyshev polynomial KAN layer with learnable edge coefficients.
- Continuous-depth Neural ODE vector field with 4th-order Runge-Kutta numerical integration.
- Multi-task predictions for Size (binary), Color (3-class), and Number (10-class).
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn


class ChebyshevKANLayer(nn.Module):
    """Kolmogorov-Arnold Network layer using Chebyshev polynomials as univariate basis."""

    def __init__(self, in_features: int, out_features: int, degree: int = 4) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.degree = degree

        # Base linear projection with residual connection
        self.base_linear = nn.Linear(in_features, out_features, bias=False)
        self.base_act = nn.SiLU()

        # Learnable Chebyshev polynomial coefficients: (out_features, in_features, degree + 1)
        self.chebyshev_coeffs = nn.Parameter(
            torch.empty(out_features, in_features, degree + 1)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.base_linear.weight, a=math.sqrt(5))
        # Initialize polynomial weights with small Gaussian noise to ensure stable training
        nn.init.normal_(self.chebyshev_coeffs, mean=0.0, std=0.05 / math.sqrt(self.in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Base residual activation
        base_out = self.base_linear(self.base_act(x))

        # 2. Normalize input to [-1, 1] for Chebyshev polynomial convergence
        x_norm = torch.tanh(x)

        # 3. Compute Chebyshev polynomials T_k(x) iteratively
        # T_0(x) = 1, T_1(x) = x, T_k(x) = 2x * T_{k-1}(x) - T_{k-2}(x)
        b_size, in_f = x.shape
        t_polys = [torch.ones_like(x_norm), x_norm]
        for k in range(2, self.degree + 1):
            t_k = 2.0 * x_norm * t_polys[-1] - t_polys[-2]
            t_polys.append(t_k)

        # Shape: (batch_size, in_features, degree + 1)
        chebyshev_basis = torch.stack(t_polys, dim=-1)

        # 4. Tensor contraction: sum over in_features and polynomial degrees
        # (batch, in_f, deg+1) x (out_f, in_f, deg+1) -> (batch, out_f)
        kan_out = torch.einsum("bid,oid->bo", chebyshev_basis, self.chebyshev_coeffs)

        return base_out + kan_out


class ODEVectorField(nn.Module):
    """Vector field dh/dt = f(h, t) for continuous-depth dynamics."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, t: float, h: torch.Tensor) -> torch.Tensor:
        return self.norm(self.net(h))


class NeuralODEBlock(nn.Module):
    """Numerical integration of ODE state using 4th-order Runge-Kutta (RK4)."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.vector_field = ODEVectorField(hidden_dim)

    def forward(self, h0: torch.Tensor, delta_t: torch.Tensor) -> torch.Tensor:
        """Integrate state h0 forward by interval delta_t:

        k1 = f(h0, t)
        k2 = f(h0 + dt/2 * k1, t + dt/2)
        k3 = f(h0 + dt/2 * k2, t + dt/2)
        k4 = f(h0 + dt * k3, t + dt)
        h1 = h0 + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
        """
        # Reshape delta_t to broadcast across hidden dimensions: (B, 1)
        if delta_t.dim() == 1:
            dt = delta_t.unsqueeze(-1)
        else:
            dt = delta_t

        k1 = self.vector_field(0.0, h0)
        k2 = self.vector_field(0.5, h0 + 0.5 * dt * k1)
        k3 = self.vector_field(0.5, h0 + 0.5 * dt * k2)
        k4 = self.vector_field(1.0, h0 + dt * k3)

        h1 = h0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return h1


class KAN_ODE_MultiTaskModel(nn.Module):
    """Multi-task neural model combining Chebyshev KAN encoding and Neural ODE state evolution."""

    def __init__(self, in_features: int, hidden_dim: int = 32, degree: int = 4) -> None:
        super().__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim

        # KAN feature projection
        self.kan_proj = ChebyshevKANLayer(in_features, hidden_dim, degree=degree)

        # Temporal recurrent encoder
        self.rnn = nn.GRU(hidden_dim, hidden_dim, batch_first=True, bidirectional=False)

        # Continuous state evolution
        self.ode_block = NeuralODEBlock(hidden_dim)

        # Multi-task classification heads
        self.size_head = nn.Linear(hidden_dim, 2)
        self.color_head = nn.Linear(hidden_dim, 3)
        self.number_head = nn.Linear(hidden_dim, 10)

    def forward(self, x: torch.Tensor, delta_t: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """Forward pass.

        x: (batch, seq_len, in_features)
        delta_t: (batch,) inter-draw timestamp intervals in seconds/normalized units.
        """
        b_size, seq_len, f_dim = x.shape

        # 1. Apply KAN layer to each timestep
        x_flat = x.view(b_size * seq_len, f_dim)
        kan_flat = self.kan_proj(x_flat)
        kan_seq = kan_flat.view(b_size, seq_len, self.hidden_dim)

        # 2. Sequence aggregation via GRU
        _, h_last = self.rnn(kan_seq)
        h0 = h_last.squeeze(0)  # (batch, hidden_dim)

        # 3. Neural ODE integration over interval
        if delta_t is None:
            delta_t = torch.ones(b_size, device=x.device)
        else:
            delta_t = delta_t.to(device=x.device, dtype=x.dtype)

        h_ode = self.ode_block(h0, delta_t)

        # 4. Multi-task output heads
        return {
            "size_logits": self.size_head(h_ode),
            "color_logits": self.color_head(h_ode),
            "number_logits": self.number_head(h_ode),
            "latent_state": h_ode,
        }
