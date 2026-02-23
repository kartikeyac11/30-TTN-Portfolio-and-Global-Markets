from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrainConfig:
    n_states: int = 3
    hidden_dim: int = 128
    depth: int = 4
    lr: float = 1e-3
    epochs: int = 2500
    batch_interior: int = 384
    batch_boundary: int = 192
    eval_points: int = 10000
    line_points: int = 500
    log_every: int = 100
    grad_clip: float = 5.0
    seed: int = 7

    w_pde: float = 1.0
    w_norm: float = 0.4
    w_orth: float = 0.6
    w_bc: float = 0.3
    w_kahler: float = 0.25
    w_anchor: float = 0.25
    w_deg: float = 0.3
    w_order: float = 0.15

    eps: float = 1e-6
    deg_tol: float = 1e-4
