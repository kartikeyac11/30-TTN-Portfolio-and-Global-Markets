from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class FreeEnergyFunctional:
    """
    Differentiable free-energy functional:
        F = E - T*S
    with
        E = <H> and H = -sum_ij J_ij cos(theta_i - theta_j) - sum_i h_i cos(theta_i)
    """

    def __init__(
        self,
        J: torch.Tensor,
        h: torch.Tensor,
        temperature: float,
        eps: float = 1e-12,
        device: torch.device | None = None,
    ):
        if temperature <= 0:
            raise ValueError("temperature must be > 0")

        if device is None:
            device = J.device if isinstance(J, torch.Tensor) else torch.device("cpu")

        self.device = device
        self.temperature = float(temperature)
        self.eps = eps

        self.J = torch.as_tensor(J, dtype=torch.float64, device=device)
        self.h = torch.as_tensor(h, dtype=torch.float64, device=device)

        if self.J.ndim != 2 or self.J.shape[0] != self.J.shape[1]:
            raise ValueError("J must be square")
        if self.h.ndim != 1 or self.h.shape[0] != self.J.shape[0]:
            raise ValueError("h must be 1D and compatible with J")

        self.J = 0.5 * (self.J + self.J.T)
        self.J.fill_diagonal_(0.0)

    def compute_probability_distribution(
        self, model: nn.Module, samples: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Energy-based distribution:
            p(x_i) = exp(-u_i) / sum_j exp(-u_j)
        """
        u = model(samples).reshape(-1)
        log_weights = -u
        log_z = torch.logsumexp(log_weights, dim=0)
        log_probs = log_weights - log_z
        probs = torch.exp(log_probs)
        return probs, u, log_probs, log_z

    def compute_energy(self, samples: torch.Tensor, probs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        theta_diff = samples.unsqueeze(2) - samples.unsqueeze(1)
        interaction = -0.5 * torch.einsum("ij,bij->b", self.J, torch.cos(theta_diff))
        field = -torch.einsum("i,bi->b", self.h, torch.cos(samples))
        energy_per_sample = interaction + field
        energy = torch.sum(probs * energy_per_sample)
        return energy, energy_per_sample

    def compute_entropy(self, probs: torch.Tensor, log_probs: torch.Tensor | None = None) -> torch.Tensor:
        if log_probs is None:
            return -torch.sum(probs * torch.log(probs + self.eps))
        return -torch.sum(probs * log_probs)

    def compute_free_energy(
        self, model: nn.Module, samples: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        samples = samples.to(self.device, dtype=torch.float64)
        probs, _, log_probs, _ = self.compute_probability_distribution(model, samples)
        energy, _ = self.compute_energy(samples, probs)
        entropy = self.compute_entropy(probs, log_probs)
        free_energy = energy - self.temperature * entropy
        return free_energy, energy, entropy, probs

    def compute_training_objective(
        self, model: nn.Module, samples: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Objective in energy-model form:
            L = E_p[H + T*u]
        with p(x) proportional to exp(-u(x)).
        """
        samples = samples.to(self.device, dtype=torch.float64)
        probs, u, log_probs, _ = self.compute_probability_distribution(model, samples)
        energy, _ = self.compute_energy(samples, probs)
        objective = torch.sum(probs * (self.temperature * u)) + energy
        entropy = self.compute_entropy(probs, log_probs)
        free_energy = energy - self.temperature * entropy
        return objective, free_energy, energy, entropy, probs
