from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn

from .kahler_geometry import KahlerGeometry


class NaturalGradientOptimizer:
    """
    Natural gradient optimizer using:
        g * delta = -eta * grad(F)
    and solving with torch.linalg.solve (never explicit inverse).
    """

    def __init__(
        self,
        model: nn.Module,
        geometry: KahlerGeometry,
        lr: float = 0.01,
        damping: float = 1e-3,
        grad_clip: float = 5.0,
        full_metric_max_params: int = 2048,
    ):
        if lr <= 0:
            raise ValueError("lr must be > 0")
        if damping < 0:
            raise ValueError("damping must be >= 0")
        if grad_clip <= 0:
            raise ValueError("grad_clip must be > 0")

        self.model = model
        self.geometry = geometry
        self.lr = lr
        self.damping = damping
        self.grad_clip = grad_clip
        self.full_metric_max_params = full_metric_max_params

    def _parameters(self) -> List[torch.Tensor]:
        return [p for p in self.model.parameters() if p.requires_grad]

    @staticmethod
    def _flatten(grads: List[torch.Tensor], params: List[torch.Tensor]) -> torch.Tensor:
        flat_chunks: List[torch.Tensor] = []
        for grad, param in zip(grads, params):
            if grad is None:
                flat_chunks.append(torch.zeros_like(param, dtype=torch.float64).reshape(-1))
            else:
                flat_chunks.append(grad.reshape(-1))
        if not flat_chunks:
            raise ValueError("No gradients found to flatten")
        return torch.cat(flat_chunks).to(torch.float64)

    def _apply_update(self, update: torch.Tensor, params: List[torch.Tensor]) -> None:
        offset = 0
        with torch.no_grad():
            for param in params:
                n = param.numel()
                delta = update[offset : offset + n].view_as(param)
                param.add_(delta)
                offset += n

    def _diag_kahler_metric(self, params: List[torch.Tensor], metric_inputs: torch.Tensor) -> torch.Tensor:
        # Scalable approximation for large models: diagonal of Fisher-like metric from K.
        K = self.geometry.compute_kahler_potential(self.model, metric_inputs)
        k_grads = torch.autograd.grad(
            K,
            params,
            create_graph=False,
            retain_graph=False,
            allow_unused=True,
        )
        k_flat = self._flatten(list(k_grads), params)
        return k_flat.pow(2) + (self.geometry.regularization + self.damping)

    def step(self, loss: torch.Tensor, metric_inputs: torch.Tensor) -> Dict[str, float]:
        params = self._parameters()
        grads = torch.autograd.grad(
            loss,
            params,
            create_graph=False,
            retain_graph=False,
            allow_unused=True,
        )
        grad_flat = self._flatten(list(grads), params)

        grad_norm = torch.linalg.vector_norm(grad_flat)
        if grad_norm > self.grad_clip:
            grad_flat = grad_flat * (self.grad_clip / (grad_norm + 1e-12))

        rhs = (-self.lr) * grad_flat
        n_params = grad_flat.numel()
        metric_type = "full"
        if n_params <= self.full_metric_max_params:
            metric = self.geometry.compute_metric(
                self.model,
                metric_inputs,
                damping=self.damping,
            )
            try:
                delta = torch.linalg.solve(metric, rhs.unsqueeze(-1)).squeeze(-1)
            except RuntimeError:
                eye = torch.eye(metric.shape[0], dtype=metric.dtype, device=metric.device)
                metric = metric + 10.0 * self.damping * eye
                delta = torch.linalg.solve(metric, rhs.unsqueeze(-1)).squeeze(-1)
            cond = self.geometry.condition_number(metric)
        else:
            metric_type = "diag"
            diag_metric = self._diag_kahler_metric(params, metric_inputs).to(torch.float64)
            delta = rhs / diag_metric
            cond = float((torch.max(diag_metric) / torch.min(diag_metric)).item())

        if not torch.isfinite(delta).all():
            raise FloatingPointError("Natural gradient produced non-finite parameter update")

        self._apply_update(delta, params)
        step_norm = torch.linalg.vector_norm(delta)

        return {
            "grad_norm": float(grad_norm.item()),
            "step_norm": float(step_norm.item()),
            "metric_condition": cond,
            "metric_type": metric_type,
        }
