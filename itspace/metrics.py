from __future__ import annotations

import torch

from .linalg import sqrtm_psd, sym


def bures_wasserstein2(
    X: torch.Tensor,
    Sigma: torch.Tensor,
    clamp: float = 0.0,
) -> torch.Tensor:
    """
    Squared Bures-Wasserstein distance between centered Gaussian covariances.

    W_2^2(X, Sigma) = tr(X) + tr(Sigma)
        - 2 tr((Sigma^{1/2} X Sigma^{1/2})^{1/2})
    """
    X = sym(X)
    Sigma = sym(Sigma)
    Sigma_sqrt = sqrtm_psd(Sigma, clamp=clamp)
    middle = sym(Sigma_sqrt @ X @ Sigma_sqrt)
    middle_sqrt = sqrtm_psd(middle, clamp=0.0)
    return torch.trace(X) + torch.trace(Sigma) - 2.0 * torch.trace(middle_sqrt)


def bures_wasserstein2_factor(
    Y: torch.Tensor,
    Sigma: torch.Tensor,
    clamp: float = 0.0,
) -> torch.Tensor:
    """
    Squared BW objective for X = Y Y^T using the low-rank factor identity.

    F(Y) = ||Y||_F^2 + tr(Sigma) - 2 ||Sigma^{1/2} Y||_*
         = ||Y||_F^2 + tr(Sigma) - 2 tr((Y^T Sigma Y)^{1/2})
    """
    Sigma = sym(Sigma)
    G = sym(Y.transpose(-2, -1) @ Sigma @ Y)
    evals = torch.linalg.eigvalsh(G)
    term = torch.sqrt(torch.clamp(evals, min=0.0)).sum()
    return (Y * Y).sum() + torch.trace(Sigma) - 2.0 * term
