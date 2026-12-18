#!/usr/bin/env bash
# Reproduce the path-supervised negative ablation (not the recommended default).
set -euo pipefail
cd "$(dirname "$0")"
for seed in 7 11 23; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python learned_compositional_memory.py \
      --n_entities 2500 --dim 48 --address_epochs 10 \
      --composition_epochs 6 --seed "$seed" --output "final_seed_${seed}"
done
python aggregate_results.py
