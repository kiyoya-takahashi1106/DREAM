#!/usr/bin/env bash

set -uo pipefail

# Paper-reported values: Adam, lr=1e-4, batch=32, epochs=30, embedding=200.
# Other architecture/missingness values below are configurable reproduction defaults.
SEEDS=(1111 2222 3333 4444 5555)
DATASET="MOSI"
NUM_CLASSES=2
EPOCHS=30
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
TRAIN_LOG_DIR="logs/train/${DATASET}/${EXP_NAME}"
TEST_LOG_DIR="logs/test/${DATASET}/${EXP_NAME}"
mkdir -p "${TRAIN_LOG_DIR}" "${TEST_LOG_DIR}"

for SEED in "${SEEDS[@]}"; do
  echo "================ Training seed=${SEED} ================"
  python -u train_stage1.py \
    --dataset "${DATASET}" \
    --seed "${SEED}" \
    --num_classes "${NUM_CLASSES}" \
    --epochs "${EPOCHS}" \
    --batch_size "${BATCH_SIZE}" \
    --learning_rate "${LEARNING_RATE}" \
    --num_heads "${NUM_HEADS}" \
    --num_layers "${NUM_LAYERS}" \
    --dim_feedforward "${DIM_FEEDFORWARD}" \
    --dropout "${DROPOUT}" \
    --conv_kernel_size "${CONV_KERNEL_SIZE}" \
    --missing_policy "${MISSING_POLICY}" \
    --missing_rate "${MISSING_RATE}" \
    --exp_name "${EXP_NAME}" \
    2>&1 | tee "${TRAIN_LOG_DIR}/seed${SEED}.log"
  TRAIN_STATUS=${PIPESTATUS[0]}

  if [[ ${TRAIN_STATUS} -ne 0 ]]; then
    echo "Training failed for seed=${SEED}; skipping test to avoid a stale checkpoint."
    continue
  fi

  CHECKPOINT="saved_models/${DATASET}/best_${EXP_NAME}/seed${SEED}.pth"
  echo "================ Testing seed=${SEED} ================"
  python -u test_stage1.py \
    --checkpoint_path "${CHECKPOINT}" \
    --dataset "${DATASET}" \
    --batch_size "${BATCH_SIZE}" \
    --seed "${SEED}" \
    --exp_name "${EXP_NAME}" \
    2>&1 | tee "${TEST_LOG_DIR}/seed${SEED}.log"
done
