#!/usr/bin/env bash
# Reproduce Table 1 of the paper on a frozen Chronos-Bolt.
#
# Recipe (held fixed across all 7 datasets, no per-dataset tuning):
#   --variant cc                 -> Wiener affine + CC integer-lag phase shift
#   --layout tiered              -> 2 detailed (256 past) + 8 dense (32 past) demos
#   --mmr_pool 20 --top_k 10     -> MMR diversification 20 -> 10
#   --mmr_lambda 0.3
#   --blend_pool_full --blend_mode softmax_tail --beta 0.15
#   --ensemble_alpha 0.60        -> consensus second-pass average
#
# Run from the repo root.  Adjust GPU=0 below to target a free device.
#
# Expected output (from a single H100, bfloat16):
#       Dataset            MSE        MAE
#       ETTh1            0.3434     0.3612    (paper 0.3434 / 0.3612)
#       ETTh2            0.2379     0.2964    (paper 0.2379 / 0.2964)
#       ETTm1            0.2671     0.3047    (paper 0.2671 / 0.3047)
#       ETTm2            0.1384     0.2188    (paper 0.1384 / 0.2188)
#       weather          0.1372     0.1729    (paper 0.1372 / 0.1729)
#       exchange_rate    0.0620     0.1715    (paper 0.0620 / 0.1715)
#       electricity      0.1119     0.2018    (paper 0.1119 / 0.2018)
#
# Numerical drift across runs is typically <= 0.001 absolute MSE due to
# bf16 reduction-order non-determinism.

set -euo pipefail
GPU=${GPU:-0}
RESULTS=${RESULTS:-results}
DATA=${DATA:-data}

DATASETS=(ETTh1 ETTh2 ETTm1 ETTm2 weather exchange_rate electricity)

for ds in "${DATASETS[@]}"; do
    python run.py \
        --dataset "$ds" --variant cc --layout tiered \
        --n_det 2 --det_hist 256 --n_dense 8 --dense_hist 32 \
        --mmr_pool 20 --mmr_lambda 0.3 --top_k 10 \
        --blend_pool_full --blend_mode softmax_tail \
        --beta 0.15 --ensemble_alpha 0.60 \
        --data_dir "$DATA" --results_dir "$RESULTS" \
        --gpu "$GPU"
done

# After all 7 finish, summarise:
python scripts/summarise_table1.py --results_dir "$RESULTS"
