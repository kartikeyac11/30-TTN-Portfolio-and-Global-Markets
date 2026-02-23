from __future__ import annotations

import torch


def overlap_matrix(psi: torch.Tensor, volume: float) -> torch.Tensor:
    if psi.ndim != 2:
        raise ValueError(f"psi must have shape [batch, states], got {tuple(psi.shape)}")
    weight = volume / float(psi.shape[0])
    return weight * (psi.conj().transpose(0, 1) @ psi)


def kahler_regularization(overlap: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if overlap.ndim != 2 or overlap.shape[0] != overlap.shape[1]:
        raise ValueError("overlap matrix must be square")

    hermitian_overlap = 0.5 * (overlap + overlap.conj().transpose(0, 1))

    eigvals = torch.linalg.eigvalsh(hermitian_overlap).real
    eigvals = torch.clamp(eigvals, min=max(eps, 1e-2))

    # K = log det(S) from projective Hilbert-space Kähler potential.
    kahler_potential = torch.mean(torch.log(eigvals))
    metric_eigenvalues = 1.0 / eigvals
    metric_loss = torch.mean((metric_eigenvalues - 1.0).pow(2))
    return kahler_potential.pow(2) + metric_loss
