#!/usr/bin/env bash
set -euo pipefail

USE_GT=false             # true: ground-truth pair labels; false: GAPS
K_ATT=12                 # L_max (1-32), ignored in GT mode
DATASET_ROOT="./pre_vh50-70/"
ATT_ROOT="./CPE_joint_detection_result/Att_score/"
CSI_EXFEAT_NAME="Dense_64"
NUM_LAYERS=4
NUM_HEADS=8

cd "$(dirname "${BASH_SOURCE[0]}")"
export MPLBACKEND=Agg

args=(--dataset_root "$DATASET_ROOT")
case "$USE_GT" in
    true)
        mode="GT"
        args+=(--use_gt)
        ;;
    false)
        if ! [[ "$K_ATT" =~ ^([1-9]|[12][0-9]|3[0-2])$ ]]; then
            echo "K_ATT must be an integer from 1 to 32." >&2
            exit 2
        fi
        mode="GAPS_Lmax${K_ATT}"
        args+=(--k_att "$K_ATT" --att_root "$ATT_ROOT")
        ;;
    *)
        echo "USE_GT must be true or false." >&2
        exit 2
        ;;
esac

require_file() {
    if [[ ! -f "$1" || ! -r "$1" || ! -s "$1" ]]; then
        echo "Missing, empty or unreadable file: $1" >&2
        exit 1
    fi
}

require_file I-ULocNet.py
require_file C-ULocNet.py
require_file ULocNet_GAPS.py
require_file "$DATASET_ROOT/UAV_pos.npz"
for split in train val test; do
    require_file "$DATASET_ROOT/ad_${split}.npy"
    require_file "$DATASET_ROOT/temp_scene_label_${split}.npy"
    if [[ "$USE_GT" == false ]]; then
        require_file "$ATT_ROOT/att_${split}.npy"
    fi
done

LOG_DIR="$(date +%Y%m%d-%H%M%S)_${mode}_$$"
RUN_DIR="./CPE_joint_localization_result/Log_${LOG_DIR}"
mkdir -p ./CPE_joint_localization_result
mkdir "$RUN_DIR"

echo "Mode: $mode"
echo "Dataset: $DATASET_ROOT"
if [[ "$USE_GT" == false ]]; then
    echo "Attention scores: $ATT_ROOT"
fi
echo "Results: $PWD/$RUN_DIR"

echo "Step 1/2: Individual localization"
python -u I-ULocNet.py "${args[@]}" --path "$RUN_DIR/ind_loc" \
    2>&1 | tee "$RUN_DIR/individual.log"
require_file "$RUN_DIR/ind_loc/model.h5"

echo "Step 2/2: Cooperative localization"
python -u C-ULocNet.py "${args[@]}" \
    --ind_dir "$LOG_DIR" \
    --CSI_exfeat_name "$CSI_EXFEAT_NAME" \
    --num_layers "$NUM_LAYERS" --num_heads "$NUM_HEADS" \
    2>&1 | tee "$RUN_DIR/cooperative.log"

echo "Localization completed. Results: $PWD/$RUN_DIR"
