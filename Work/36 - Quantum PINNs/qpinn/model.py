from __future__ import annotations

import torch
import torch.nn as nn


class ComplexPINN(nn.Module):
    def __init__(self, input_dim: int, n_states: int, hidden_dim: int = 128, depth: int = 4):
        super().__init__()
        if input_dim <= 0:
            raise ValueError("input_dim must be > 0")
        if n_states <= 0:
            raise ValueError("n_states must be > 0")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be > 0")
        if depth <= 0:
            raise ValueError("depth must be > 0")

        layers: list[nn.Module] = [nn.Linear(input_dim, hidden_dim), nn.Tanh()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, 2 * n_states))
        self.net = nn.Sequential(*layers)
        self.n_states = n_states

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(x)
        psi_r, psi_i = torch.chunk(out, chunks=2, dim=1)
        return psi_r, psi_i
