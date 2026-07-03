from __future__ import annotations

from typing import Tuple

import torch


def sym(A: torch.Tensor) -> torch.Tensor:
    """Return the symmetric part of a square matrix."""
    return 0.5 * (A + A.transpose(-2, -1))


def eigh_psd(
    A: torch.Tensor,
    clamp: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Eigen-decomposition of a symmetric matrix with optional eigenvalue clamp."""
    A = sym(A)
    evals, evecs = torch.linalg.eigh(A)
    if clamp is not None:
        evals = torch.clamp(evals, min=clamp)
    return evals, evecs


def sqrtm_psd(A: torch.Tensor, clamp: float = 0.0) -> torch.Tensor:
    """Principal square root of a PSD matrix using an eigen-decomposition."""
    evals, evecs = eigh_psd(A, clamp=clamp)
    sqrt_evals = torch.sqrt(torch.clamp(evals, min=0.0))
    return (evecs * sqrt_evals.unsqueeze(-2)) @ evecs.transpose(-2, -1)


def invsqrtm_psd(
    A: torch.Tensor,
    clamp: float = 0.0,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Pseudo-inverse square root of a PSD matrix."""
    evals, evecs = eigh_psd(A, clamp=clamp)
    evals = torch.clamp(evals, min=0.0)
    inv_sqrt = torch.zeros_like(evals)
    mask = evals > eps
    inv_sqrt[mask] = torch.rsqrt(evals[mask])
    return (evecs * inv_sqrt.unsqueeze(-2)) @ evecs.transpose(-2, -1)


def rank_r_factor(
    X: torch.Tensor,
    rank: int,
    clamp: float = 0.0,
) -> torch.Tensor:
    """
    Return a rank-r square-root factor Y such that Y Y^T approximates X
    by the top-r PSD truncation.
    """
    if rank <= 0:
        raise ValueError("rank must be positive.")

    evals, evecs = eigh_psd(X, clamp=clamp)
    idx = torch.argsort(evals, descending=True)[:rank]
    vals = torch.clamp(evals[idx], min=0.0)
    vecs = evecs[:, idx]
    return vecs * torch.sqrt(vals).unsqueeze(0)
