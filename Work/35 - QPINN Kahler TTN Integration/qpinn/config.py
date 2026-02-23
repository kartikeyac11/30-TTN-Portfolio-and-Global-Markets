from __future__ import annotations

from dataclasses import dataclass


@dataclass
class QPINNConfig:
    market: str = "SP500"
    temperature: float = 1.0
    n_max: int = 8
    hidden_dim: int = 128
    n_layers: int = 4
    pretrain_steps: int = 200
    pretrain_max_steps: int = 4000
    pretrain_target_mse: float = 1e-6
    pretrain_batch_size: int = 256
    pretrain_lr: float = 1e-3
    train_steps: int = 2000
    train_batch_size: int = 256
    natural_lr: float = 0.01
    damping: float = 1e-3
    metric_regularization: float = 1e-6
    grad_clip: float = 5.0
    eval_batches: int = 8
    eval_batch_size: int = 512
    force_synthetic_data: bool = False
    seed: int = 42
    model_file: str = "qpinn_model.pt"
    history_file: str = "qpinn_history.json"
