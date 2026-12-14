#!/bin/bash

set -eo pipefail
# ============================================================
# Environment
# ============================================================
WORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${WORK_DIR}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MPLBACKEND=Agg

# ============================================================
# Create a shared result directory
# ============================================================

FORMATTED_TIME=$(date +"%Y%m%d-%H%M%S")

HEIGHT_LOW=50
HEIGHT_HIGH=70

MAIN_PATH="${WORK_DIR}/CPE_joint_detection_result"
RECORD_PATH="${MAIN_PATH}/Log_${FORMATTED_TIME}_${HEIGHT_LOW}-${HEIGHT_HIGH}"
DATASET_ROOT="./pre_vh${HEIGHT_LOW}-${HEIGHT_HIGH}/"

mkdir -p "${MAIN_PATH}"
mkdir "${RECORD_PATH}"

export DET_MAIN_PATH="${MAIN_PATH}"
export DET_RECORD_PATH="${RECORD_PATH}"
export DATASET_ROOT="${DATASET_ROOT}"

echo "============================================================"
echo "GPU          : ${CUDA_VISIBLE_DEVICES}"
echo "Python       : $(which python)"
echo "Working dir  : ${WORK_DIR}"
echo "Dataset root : ${DATASET_ROOT}"
echo "Record path  : ${RECORD_PATH}"
echo "Start time   : $(date)"
echo "============================================================"

# ============================================================
# Step 1: Training
# ============================================================

echo "Step 1: I-UDetNet & C-UDetNet joint training"

python UDetNet_train.py
echo "Training completed"

# ============================================================
# Step 2: Evaluation
# ============================================================

echo "Step 2: I-UDetNet & C-UDetNet evaluation"

python UDetNet_evaluate.py

echo "Evaluation completed"

# ============================================================
# Step 3: Attention visualization
# ============================================================

echo "Step 3: Attention visualization"

python UDetNet_plot_attention.py

echo "Visualization completed"

# ============================================================
# Finished
# ============================================================

echo "============================================================"
echo "Pipeline completed successfully."
echo "Result directory: ${RECORD_PATH}"
echo "Finished"
echo "============================================================"