from __future__ import annotations

import torch

from itspace import bures_wasserstein2_factor, itspace_align, rank_r_factor


def make_spd(d: int, seed: int = 0, dtype=torch.float64) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(d, d, generator=g, dtype=dtype)
    return A @ A.T + 1e-3 * torch.eye(d, dtype=dtype)


def main() -> None:
    torch.set_default_dtype(torch.float64)

    d = 64
    r = 8
    n_steps = 10
    lam = 6.0

    Sigma_target = make_spd(d, seed=0)
    X0 = make_spd(d, seed=1)

    # Initialize a rank-r covariance factor from X0.
    Y0 = rank_r_factor(X0, rank=r)

    result = itspace_align(
        Y0,
        Sigma_target,
        lam=lam,
        n_steps=n_steps,
        polar="svd",
        return_path=False,
        objective_fn=bures_wasserstein2_factor,
    )

    print("ITSPACE minimal example")
    print(f"d={d}, r={r}, steps={n_steps}, lambda={lam}")
    print()
    print("BW objective values:")
    for k, value in enumerate(result.objective_values):
        print(f"  step {k:02d}: {value:.6e}")

    print()
    print("Certificate gaps:")
    for k, gap in enumerate(result.certificate_gaps, start=1):
        print(f"  step {k:02d}: {gap:.3e}")

    X_final = result.Y @ result.Y.T
    X_final = 0.5 * (X_final + X_final.T)
    eig_min = torch.linalg.eigvalsh(X_final).min().item()
    rank_est = torch.linalg.matrix_rank(X_final).item()

    print()
    print(f"Final covariance min eigenvalue: {eig_min:.3e}")
    print(f"Estimated rank: {rank_est}")


if __name__ == "__main__":
    main()
