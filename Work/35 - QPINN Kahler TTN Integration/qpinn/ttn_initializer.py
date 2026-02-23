from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn


class TTNInitializer:
    """
    Initializes energy-based network from TTN marginals by fitting:
        p_theta(x) ~= P_TTN(x), where p_theta(x) ~ exp(-u_theta(x)).
    using a factorized approximation from single-site TTN marginals.
    """

    def __init__(
        self,
        input_dim: int,
        grid_size: int = 128,
        device: torch.device | None = None,
        eps: float = 1e-12,
    ):
        if input_dim <= 0:
            raise ValueError("input_dim must be > 0")
        if grid_size < 16:
            raise ValueError("grid_size must be >= 16")

        self.input_dim = input_dim
        self.grid_size = grid_size
        self.eps = eps
        self.device = device or torch.device("cpu")

        self.theta_grid = torch.linspace(
            -np.pi,
            np.pi,
            grid_size,
            dtype=torch.float64,
            device=self.device,
        )
        self._asset_probs: torch.Tensor | None = None

    def _fourier_to_angle_density(self, marginal_coeffs: torch.Tensor) -> torch.Tensor:
        coeff = marginal_coeffs.detach().to(dtype=torch.float64, device=self.device).flatten()
        n_max = (coeff.numel() - 1) // 2
        density = torch.zeros_like(self.theta_grid)
        for idx, n in enumerate(range(-n_max, n_max + 1)):
            density = density + coeff[idx] * torch.cos(n * self.theta_grid)
        density = torch.clamp(density, min=0.0)
        total = density.sum()
        if total <= self.eps:
            density = torch.ones_like(density) / float(density.numel())
        else:
            density = density / total
        return density

    def build_target_distribution(self, ttn_marginals: Dict[int, torch.Tensor]) -> torch.Tensor:
        leaf_ids = sorted(ttn_marginals.keys())
        if len(leaf_ids) != self.input_dim:
            raise ValueError(
                f"Marginal count ({len(leaf_ids)}) does not match input_dim ({self.input_dim})"
            )

        probs: List[torch.Tensor] = []
        for leaf in leaf_ids:
            probs.append(self._fourier_to_angle_density(ttn_marginals[leaf]))
        self._asset_probs = torch.stack(probs, dim=0)
        return self._asset_probs

    def sample_batch(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._asset_probs is None:
            raise RuntimeError("Target distribution has not been built. Call build_target_distribution first.")
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")

        probs = self._asset_probs
        sample_idx = torch.stack(
            [torch.multinomial(probs[i], batch_size, replacement=True) for i in range(self.input_dim)],
            dim=1,
        )
        samples = self.theta_grid[sample_idx]

        asset_ids = torch.arange(self.input_dim, device=self.device).unsqueeze(0).expand(batch_size, -1)
        selected = probs[asset_ids, sample_idx]
        log_target = torch.sum(torch.log(selected + self.eps), dim=1)
        target = torch.exp(log_target - torch.max(log_target))
        target = target / (torch.sum(target) + self.eps)
        return samples, target

    def pretrain(
        self,
        model: nn.Module,
        ttn_marginals: Dict[int, torch.Tensor],
        steps: int = 200,
        batch_size: int = 256,
        lr: float = 1e-3,
        grad_clip: float = 5.0,
        target_mse: float = 1e-6,
        max_steps: int | None = None,
        verbose_every: int = 50,
    ) -> Dict[str, List[float]]:
        if steps <= 0:
            raise ValueError("steps must be > 0")
        if lr <= 0:
            raise ValueError("lr must be > 0")
        if target_mse <= 0:
            raise ValueError("target_mse must be > 0")
        if max_steps is not None and max_steps < steps:
            raise ValueError("max_steps must be >= steps")

        self.build_target_distribution(ttn_marginals)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        max_total_steps = max_steps if max_steps is not None else steps

        history: Dict[str, List[float]] = {"loss": []}
        threshold_reported = False
        for step in range(max_total_steps):
            optimizer.zero_grad(set_to_none=True)
            samples, target_probs = self.sample_batch(batch_size)
            u = model(samples).reshape(-1)
            pred_probs = torch.softmax(-u, dim=0)

            loss = torch.mean((pred_probs - target_probs) ** 2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            loss_value = float(loss.item())
            history["loss"].append(loss_value)
            should_report = verbose_every > 0 and ((step + 1) % verbose_every == 0 or step == 0)
            if loss_value <= target_mse and not threshold_reported:
                should_report = True
                threshold_reported = True
            if should_report:
                print(f"[TTNInitializer] Step {step + 1:04d}/{max_total_steps}  loss={loss_value:.8f}")

            # Require at least `steps` optimization iterations, then allow early stop at the target precision.
            if (step + 1) >= steps and loss_value <= target_mse:
                break

        return history
