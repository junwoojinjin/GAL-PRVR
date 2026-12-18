#!/bin/bash
# GAL — train the final model on a leave-one-out split (3 source domains, 1 unseen target).
# All final hyperparameters are the config defaults (Configs/msdg.py), so no extra flags needed.
#
# Usage:
#   GPU=0 SEED=9527 TARGET=tvr bash train.sh          # single target
#   GPU=0 SEED=9527 TARGETS="tvr act cha qvh" bash train.sh
set -e
GPU=${GPU:-0}; SEED=${SEED:-9527}
RESULTS_ROOT=${RESULTS_ROOT:-./results}
DATA_ROOT=${DATA_ROOT:-./dataset}   # dir holding {tvr,activitynet,charades,qvhighlights}/
CODES_ROOT=${CODES_ROOT:-"$(cd "$(dirname "$0")/.." && pwd)"}
TARGETS=(${TARGETS:-${TARGET:-tvr act cha qvh}})

get_sources() {
    case "$1" in
        tvr) echo "act cha qvh" ;;
        act) echo "tvr cha qvh" ;;
        cha) echo "tvr act qvh" ;;
        qvh) echo "tvr act cha" ;;
        *)   echo "unknown target: $1" >&2; exit 1 ;;
    esac
}

cd "$CODES_ROOT/src"
for TARGET in "${TARGETS[@]}"; do
    SRCS="$(get_sources "$TARGET")"
    model_name="GAL_${TARGET}_s${SEED}"
    echo "##### TRAIN target=$TARGET  sources=($SRCS)  seed=$SEED  gpu=$GPU  model=$model_name #####"
    python main.py \
        --gpu "$GPU" --seed "$SEED" \
        --source_datasets $SRCS \
        --model_name "$model_name" \
        --results_root "$RESULTS_ROOT" --data_root "$DATA_ROOT"
done
echo "##### DONE #####"
