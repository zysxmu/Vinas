#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 DATASET_NAME [RUN_NAME]" >&2
  exit 2
fi

DATASET="$1"
RUN_NAME="${2:-${DATASET}}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
BLOCK_SIZE="${BLOCK_SIZE:-1026}"
PRETRAINED_PATH="${PRETRAINED_PATH:-model_ckpt/pretrain/ckpt.pt}"
OUT_DIR="${OUT_DIR:-model_ckpt/sft/${DATASET}}"

python scripts/preflight.py sft \
  --dataset "${DATASET}" \
  --checkpoint "${PRETRAINED_PATH}" \
  --expected-gpus "${NPROC_PER_NODE}" \
  --grad-accum "${GRAD_ACCUM}" \
  --block-size "${BLOCK_SIZE}"

EXTRA_ARGS=()
if [[ -n "${MAX_ITERS:-}" ]]; then
  EXTRA_ARGS+=("--max_iters=${MAX_ITERS}" "--lr_decay_iters=${MAX_ITERS}")
fi

torchrun --standalone --nproc_per_node="${NPROC_PER_NODE}" \
  train_virus_sft.py config/train_gptvirus_sft.py \
  --dataset="${DATASET}" \
  --out_dir="${OUT_DIR}" \
  --pretrained_path="${PRETRAINED_PATH}" \
  --wandb_run_name="${RUN_NAME}" \
  --block_size="${BLOCK_SIZE}" \
  --gradient_accumulation_steps="${GRAD_ACCUM}" \
  "${EXTRA_ARGS[@]}"
