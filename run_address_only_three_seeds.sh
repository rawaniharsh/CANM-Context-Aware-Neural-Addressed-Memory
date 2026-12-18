#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for seed in 7 11 23; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python run_address_only_ablation.py --seed "$seed" --outdir "address_only_seed_${seed}"
done
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python evaluate_long_hops.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python evaluate_address_only_updates.py
