from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


class KahlerGeometry:
    """
    Full Kähler geometry utilities based on the potential:
        K = log(<Psi|Psi>)
    """

    def __init__(self, regularization: float = 1e-6, eps: float = 1e-12):
        self.regularization = regularization
        self.eps = eps

    def compute_kahler_potential(self, model: nn.Module, samples: torch.Tensor) -> torch.Tensor:
        # For energy model p(x) ~ exp(-u(x)), use K = log Z_theta.
        u = model(samples).reshape(-1)
        return torch.logsumexp(-u, dim=0)

    def compute_metric(
        self,
        model: nn.Module,
        samples: torch.Tensor,
        damping: float = 1e-3,
    ) -> torch.Tensor:
        params = [p for p in model.parameters() if p.requires_grad]
        if not params:
            raise ValueError("Model has no trainable parameters")

        kahler_potential = self.compute_kahler_potential(model, samples)
        grad_k = torch.autograd.grad(
            kahler_potential,
            params,
            create_graph=True,
            retain_graph=True,
            allow_unused=False,
        )
        grad_flat = torch.cat([g.reshape(-1) for g in grad_k])
        n_params = grad_flat.numel()
        if n_params == 0:
            raise ValueError("Flattened gradient is empty")

        metric = torch.zeros((n_params, n_params), dtype=torch.float64, device=grad_flat.device)
        for row in range(n_params):
            second = torch.autograd.grad(
                grad_flat[row],
                params,
                retain_graph=True,
                create_graph=False,
                allow_unused=True,
            )
            row_flat: List[torch.Tensor] = []
            for value, param in zip(second, params):
                if value is None:
                    row_flat.append(torch.zeros_like(param, dtype=torch.float64).reshape(-1))
                else:
                    row_flat.append(value.reshape(-1))
            metric[row] = torch.cat(row_flat).detach()

        metric = 0.5 * (metric + metric.T)
        metric = self._make_positive_definite(metric, damping=damping)
        return metric

    def _make_positive_definite(self, metric: torch.Tensor, damping: float) -> torch.Tensor:
        n = metric.shape[0]
        eye = torch.eye(n, dtype=metric.dtype, device=metric.device)
        metric = metric + (self.regularization + damping) * eye

        eigvals, eigvecs = torch.linalg.eigh(metric)
        min_eval = self.regularization + damping
        eigvals = torch.clamp(eigvals, min=min_eval)
        stabilized = eigvecs @ torch.diag(eigvals) @ eigvecs.T
        stabilized = 0.5 * (stabilized + stabilized.T)
        return stabilized

    @staticmethod
    def condition_number(metric: torch.Tensor) -> float:
        eigvals = torch.linalg.eigvalsh(metric)
        eigvals = torch.clamp(eigvals, min=1e-15)
        return float((eigvals.max() / eigvals.min()).item())
