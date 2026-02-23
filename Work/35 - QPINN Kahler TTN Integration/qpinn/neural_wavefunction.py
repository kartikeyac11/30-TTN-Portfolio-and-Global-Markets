from __future__ import annotations

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """Linear -> GELU -> Linear -> Residual -> LayerNorm block."""

    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim, dtype=torch.float64)
        self.fc2 = nn.Linear(dim, dim, dtype=torch.float64)
        self.norm = nn.LayerNorm(dim, dtype=torch.float64)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        x = x + residual
        x = self.norm(x)
        return x


class NeuralWavefunction(nn.Module):
    """
    Energy-based neural variational state for QPINN.

    Architecture:
    input -> Linear -> GELU -> [ResidualBlock] * n_layers -> Linear(1)
    output is scalar energy u_theta(x).
    """

    def __init__(self, input_dim: int, hidden_dim: int = 128, n_layers: int = 4):
        super().__init__()
        if input_dim <= 0:
            raise ValueError("input_dim must be > 0")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be > 0")
        if n_layers <= 0:
            raise ValueError("n_layers must be > 0")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers

        self.input_proj = nn.Linear(input_dim, hidden_dim, dtype=torch.float64)
        self.blocks = nn.ModuleList([ResidualBlock(hidden_dim) for _ in range(n_layers)])
        self.output_layer = nn.Linear(hidden_dim, 1, dtype=torch.float64)
        self.act = nn.GELU()

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2:
            raise ValueError(f"Expected rank-2 input [batch, dim], got shape={tuple(x.shape)}")
        if x.shape[1] != self.input_dim:
            raise ValueError(f"Expected input_dim={self.input_dim}, got {x.shape[1]}")

        x = x.to(dtype=torch.float64)
        x = self.input_proj(x)
        x = self.act(x)

        for block in self.blocks:
            x = block(x)

        u = self.output_layer(x).squeeze(-1)
        return u.to(torch.float64)
