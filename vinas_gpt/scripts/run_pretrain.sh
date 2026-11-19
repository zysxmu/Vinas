#!/usr/bin/env bash
set -euo pipefail

NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
DATASET="${DATASET:-virus-v3}"
GRAD_ACCUM="${GRAD_ACCUM:-40}"
BLOCK_SIZE="${BLOCK_SIZE:-512}"

python scripts/preflight.py pretrain \
  --dataset "${DATASET}" \
  --expected-gpus "${NPROC_PER_NODE}" \
  --grad-accum "${GRAD_ACCUM}" \
  --block-size "${BLOCK_SIZE}"

EXTRA_ARGS=()
if [[ -n "${MAX_ITERS:-}" ]]; then
  EXTRA_ARGS+=("--max_iters=${MAX_ITERS}" "--lr_decay_iters=${MAX_ITERS}")
fi

torchrun --standalone --nproc_per_node="${NPROC_PER_NODE}" \
  train_virus.py config/train_gptvirus_medium.py \
  --dataset="${DATASET}" \
  --block_size="${BLOCK_SIZE}" \
  --gradient_accumulation_steps="${GRAD_ACCUM}" \
  "${EXTRA_ARGS[@]}"
