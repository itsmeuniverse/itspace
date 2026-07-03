# ITSPACE: Monotone Gaussian Optimal Transport Updates

Official implementation for **ITSPACE: Monotone Gaussian Optimal Transport Updates**, accepted to **ICML 2026**.

**ITSPACE** is a certified few-step Gaussian optimal transport method for low-rank covariance alignment. It optimizes the exact Bures-Wasserstein objective on covariance matrices through closed-form updates in a square-root factorization, preserving PSD/rank structure by construction and providing monotone descent guarantees under exact polar certificates.

## Links

- Project page: https://itsmeuniverse.github.io/itspace/
- Paper: https://arxiv.org/abs/2606.30523
- arXiv HTML: https://arxiv.org/html/2606.30523v1
- OpenReview: https://openreview.net/forum?id=BdCjuNqZst&noteId=4MHUZDOISd
- Poster: https://itsmeuniverse.github.io/itspace/poster.pdf
- 5-minute video: https://recorder-v3.slideslive.com/#/share?share=112914&s=04610793-729e-4487-99d9-e95ac33568a1
- Personal website: https://itsmeuniverse.github.io/
## Installation

```bash
git clone https://github.com/itsmeuniverse/itspace.git
cd itspace
pip install -e .
```

## Minimal example

```bash
python examples/minimal.py
```

Expected behavior: the Bures-Wasserstein objective should decrease over ITSPACE iterations when using the exact SVD polar certificate.

## Basic usage

```python
import torch

from itspace import itspace_align, rank_r_factor, bures_wasserstein2_factor

d = 64
r = 8

A = torch.randn(d, d, dtype=torch.float64)
Sigma_target = A @ A.T + 1e-3 * torch.eye(d, dtype=torch.float64)

B = torch.randn(d, d, dtype=torch.float64)
X0 = B @ B.T + 1e-3 * torch.eye(d, dtype=torch.float64)
Y0 = rank_r_factor(X0, rank=r)

result = itspace_align(
    Y0,
    Sigma_target,
    lam=6.0,
    n_steps=10,
    polar="svd",
    objective_fn=bures_wasserstein2_factor,
)

Y_final = result.Y
X_final = Y_final @ Y_final.T
```

## Repository structure

```text
itspace/              Clean reusable implementation
examples/             Minimal runnable examples
tutorials/            Tutorials and notebooks
paper_experiments/    ICML paper reproduction scripts and configs
docs/                 GitHub Pages project page
```

## Reproducing paper experiments

The full ICML experiment reproduction package is under `paper_experiments/`.

```bash
cd paper_experiments
conda env create -f environment.yml
conda activate itspace_exps

python check_data.py
python run_all.py --device cpu
```

Dataset packs are not included in this repository. See `paper_experiments/README.md` for the expected data directory structure.

## Citation

```bibtex
@inproceedings{na2026itspace,
  title     = {ITSPACE: Monotone Gaussian Optimal Transport Updates},
  author    = {Na, Woojoo and Dy, Jennifer},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  year      = {2026}
}
```

## License

The code is released under the GPL-3.0 License. The paper PDF is distributed under the license selected at arXiv submission.