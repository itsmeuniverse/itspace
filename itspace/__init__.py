"""ITSPACE: Monotone Gaussian Optimal Transport Updates."""

from .core import ITSPACEResult, itspace_align, itspace_step, polar_factor
from .metrics import bures_wasserstein2, bures_wasserstein2_factor
from .linalg import sym, sqrtm_psd, rank_r_factor

__all__ = [
    "ITSPACEResult",
    "itspace_align",
    "itspace_step",
    "polar_factor",
    "bures_wasserstein2",
    "bures_wasserstein2_factor",
    "sym",
    "sqrtm_psd",
    "rank_r_factor",
]
