from __future__ import annotations

import torch


def batch_laplacian(field: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    if field.ndim != 2:
        raise ValueError(f"field must have shape [batch, states], got {tuple(field.shape)}")
    if x.ndim != 2:
        raise ValueError(f"x must have shape [batch, dim], got {tuple(x.shape)}")
    if not x.requires_grad:
        raise ValueError("x must require gradients to compute Laplacian")

    components: list[torch.Tensor] = []
    for state_idx in range(field.shape[1]):
        y = field[:, state_idx : state_idx + 1]
        grad = torch.autograd.grad(
            y,
            x,
            grad_outputs=torch.ones_like(y),
            create_graph=True,
            retain_graph=True,
        )[0]
        lap = torch.zeros_like(y)
        for dim_idx in range(x.shape[1]):
            grad_d = grad[:, dim_idx : dim_idx + 1]
            second = torch.autograd.grad(
                grad_d,
                x,
                grad_outputs=torch.ones_like(grad_d),
                create_graph=True,
                retain_graph=True,
            )[0][:, dim_idx : dim_idx + 1]
            lap = lap + second
        components.append(lap)
    return torch.cat(components, dim=1)
