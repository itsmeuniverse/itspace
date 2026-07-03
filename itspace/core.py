from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import torch

from .linalg import invsqrtm_psd, sqrtm_psd, sym


PolarMode = Literal["svd", "gram"]


@dataclass
class ITSPACEResult:
    """Container returned by itspace_align."""
    Y: torch.Tensor
    covariances: Optional[list[torch.Tensor]]
    objective_values: Optional[list[float]]
    certificate_gaps: Optional[list[float]]


def polar_factor(
    A: torch.Tensor,
    mode: PolarMode = "svd",
    eps: float = 1e-12,
) -> tuple[torch.Tensor, float]:
    """
    Compute a thin polar/Procrustes certificate for A.

    Parameters
    ----------
    A:
        Matrix of shape (d, r).
    mode:
        "svd" uses compact SVD A = U diag(s) V^T and returns U V^T.
        "gram" uses A (A^T A)^(-1/2), useful when r << d.
    eps:
        Numerical threshold for the Gram route.

    Returns
    -------
    Q:
        Polar certificate with shape (d, r).
    certificate_gap:
        Nuclear-norm certificate gap ||A||_* - tr(Q^T A), clamped at zero.
    """
    if A.ndim != 2:
        raise ValueError(f"A must be a 2D matrix, got shape {tuple(A.shape)}")

    if mode == "svd":
        U, s, Vh = torch.linalg.svd(A, full_matrices=False)
        Q = U @ Vh
        nuc = s.sum()
    elif mode == "gram":
        G = sym(A.transpose(-2, -1) @ A)
        evals = torch.linalg.eigvalsh(G)
        nuc = torch.sqrt(torch.clamp(evals, min=0.0)).sum()
        Q = A @ invsqrtm_psd(G, clamp=0.0, eps=eps)
    else:
        raise ValueError(f"Unknown polar mode: {mode}")

    cert_gap = nuc - torch.trace(Q.transpose(-2, -1) @ A)
    cert_gap = float(torch.clamp(cert_gap, min=0.0).detach().cpu().item())
    return Q, cert_gap


def itspace_step(
    Y: torch.Tensor,
    Sigma_sqrt: torch.Tensor,
    lam: float = 6.0,
    polar: PolarMode = "svd",
) -> tuple[torch.Tensor, float]:
    """
    One ITSPACE update.

    Implements:
        alpha = 2 lam / (1 + 2 lam)
        Q_k = polar(Sigma_sqrt @ Y_k)
        Y_{k+1} = alpha Sigma_sqrt Q_k + (1 - alpha) Y_k
    """
    if lam <= 0:
        raise ValueError("lam must be positive.")

    alpha = (2.0 * lam) / (1.0 + 2.0 * lam)
    A = Sigma_sqrt @ Y
    Q, cert_gap = polar_factor(A, mode=polar)
    Y_next = alpha * (Sigma_sqrt @ Q) + (1.0 - alpha) * Y
    return Y_next, cert_gap


def itspace_align(
    Y0: torch.Tensor,
    Sigma_target: torch.Tensor,
    lam: float = 6.0,
    n_steps: int = 10,
    polar: PolarMode = "svd",
    return_path: bool = False,
    objective_fn=None,
) -> ITSPACEResult:
    """
    Run ITSPACE from an initial low-rank factor Y0 toward target covariance Sigma_target.
    """
    if n_steps < 0:
        raise ValueError("n_steps must be nonnegative.")

    Y = Y0.clone()
    Sigma_target = sym(Sigma_target)
    Sigma_sqrt = sqrtm_psd(Sigma_target, clamp=0.0)

    covariances = [] if return_path else None
    objective_values = [] if objective_fn is not None else None
    certificate_gaps: list[float] = []

    if return_path:
        covariances.append(sym(Y @ Y.transpose(-2, -1)))
    if objective_fn is not None:
        objective_values.append(float(objective_fn(Y, Sigma_target)))

    for _ in range(n_steps):
        Y, cert_gap = itspace_step(Y, Sigma_sqrt, lam=lam, polar=polar)
        certificate_gaps.append(cert_gap)

        if return_path:
            covariances.append(sym(Y @ Y.transpose(-2, -1)))
        if objective_fn is not None:
            objective_values.append(float(objective_fn(Y, Sigma_target)))

    return ITSPACEResult(
        Y=Y,
        covariances=covariances,
        objective_values=objective_values,
        certificate_gaps=certificate_gaps,
    )
