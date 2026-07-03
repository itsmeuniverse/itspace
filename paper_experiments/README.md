# ITSPACE Paper Experiments

This directory contains the experiment reproduction code for:

**ITSPACE: Monotone Gaussian Optimal Transport Updates**  
Woojoo Na and Jennifer Dy  
Accepted to ICML 2026

The scripts reproduce the covariance-alignment and CovDrift-MR downstream experiments reported in the paper.

## Data

Dataset packs are not included. Place the dataset pack directories under:

```text
data/
  camelyon17_train_to_test/
  visda2017_train_to_validation/
  terra_cct20_loc38_43_to_46_100_r50avgpool2048_fullcov/
```

Verify packs:

```bash
python check_data.py
```

## Environment

```bash
conda env create -f environment.yml
conda activate itspace_exps
```

Some configurations may be harder to run on Windows/macOS due to CUDA/BLAS/toolchain issues. A Linux machine is recommended.

## Reproduce results

Run all experiments:

```bash
python run_all.py --device cpu
```

Alignment only:

```bash
python run_alignment.py --device cpu
```

Downstream only:

```bash
python run_covdrift.py --device cpu
```

Outputs are written under:

```text
results/paper_runs/**/paper_artifacts/
```

## Configs

Exact settings used for the paper are recorded in:

```text
paper_configs/alignment.json
paper_configs/covdrift.json
```