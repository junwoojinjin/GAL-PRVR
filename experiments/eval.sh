#!/bin/bash
# GAL — eval-only. Loads a checkpoint and prints, for the given leave-one-out split:
#   per-source Rsum (3 domains) · source-combined-pool Rsum · unseen-target Rsum.
#
# Usage:
#   GPU=0 TARGET=tvr CKPT=/path/to/best_combined.ckpt bash eval.sh
#   # or by convention under RESULTS_ROOT:
#   GPU=0 TARGET=tvr SEED=9527 RESULTS_ROOT=./results bash eval.sh
set -e
GPU=${GPU:-0}; SEED=${SEED:-9527}; TARGET=${TARGET:-tvr}
RESULTS_ROOT=${RESULTS_ROOT:-./results}
DATA_ROOT=${DATA_ROOT:-./dataset}   # dir holding {tvr,activitynet,charades,qvhighlights}/
CODES_ROOT=${CODES_ROOT:-"$(cd "$(dirname "$0")/.." && pwd)"}
MODEL_NAME=${MODEL_NAME:-GAL_${TARGET}_s${SEED}}

case "$TARGET" in
    tvr) SOURCES="act cha qvh"; SRC_DIR="activitynet_charades_qvhighlights" ;;
    act) SOURCES="tvr cha qvh"; SRC_DIR="tvr_charades_qvhighlights" ;;
    cha) SOURCES="tvr act qvh"; SRC_DIR="tvr_activitynet_qvhighlights" ;;
    qvh) SOURCES="tvr act cha"; SRC_DIR="tvr_activitynet_charades" ;;
    *) echo "Unknown TARGET=$TARGET (expected tvr|act|cha|qvh)"; exit 1 ;;
esac

CKPT=${CKPT:-$RESULTS_ROOT/msdg_${SRC_DIR}/${MODEL_NAME}/best_combined.ckpt}
[[ -f "$CKPT" ]] || { echo "ckpt not found: $CKPT"; exit 1; }

echo "##### EVAL — target=$TARGET sources=($SOURCES) ckpt=$CKPT GPU=$GPU #####"
cd "$CODES_ROOT/src"
python main.py --eval --gpu "$GPU" --resume "$CKPT" \
    --source_datasets $SOURCES --seed "$SEED" \
    --results_root "$RESULTS_ROOT" --data_root "$DATA_ROOT"
echo "##### DONE #####"
