#!/usr/bin/env bash

set -uo pipefail

SEEDS=(1111 2222 3333 4444 5555)
DATASET="MOSI"
BATCH_SIZE=32
LEARNING_RATE="1e-4"
NUM_HEADS=10
NUM_LAYERS=1
DIM_FEEDFORWARD=800
DROPOUT="0.1"
CONV_KERNEL_SIZE=3
MISSING_POLICY="mixed_inter"
MISSING_RATE="0.5"

EXP_NAME="lr${LEARNING_RATE}_d200_h${NUM_HEADS}_l${NUM_LAYERS}_ff${DIM_FEEDFORWARD}_do${DROPOUT}_k${CONV_KERNEL_SIZE}_mp${MISSING_POLICY}_mr${MISSING_RATE}"
TEST_LOG_DIR="logs/test/${DATASET}/${EXP_NAME}"
mkdir -p "${TEST_LOG_DIR}"

for SEED in "${SEEDS[@]}"; do
  CHECKPOINT="saved_models/${DATASET}/best_${EXP_NAME}/seed${SEED}.pth"
  if [[ ! -f "${CHECKPOINT}" ]]; then
    echo "Checkpoint not found, skipping: ${CHECKPOINT}"
    continue
  fi

  echo "================ Testing seed=${SEED} ================"
  python -u test_stage1.py \
    --checkpoint_path "${CHECKPOINT}" \
    --dataset "${DATASET}" \
    --batch_size "${BATCH_SIZE}" \
    --seed "${SEED}" \
    --exp_name "${EXP_NAME}" \
    2>&1 | tee "${TEST_LOG_DIR}/seed${SEED}.log"
done
