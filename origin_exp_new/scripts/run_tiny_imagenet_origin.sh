#!/bin/bash
# Run Tiny-ImageNet, ImageNette and ImageNet sweeps on class-organized image folders.
# Incomplete runs are removed before each launch.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$SCRIPT_DIR/../../origin_exp/code}"
TINY_DATA="${TINY_DATA:?Set TINY_DATA to its training ImageFolder}"
INETTE_DATA="${INETTE_DATA:?Set INETTE_DATA to its training ImageFolder}"
IMAGENET_DATA="${IMAGENET_DATA:?Set IMAGENET_DATA to its training ImageFolder}"
SAVE_ROOT="${SAVE_ROOT:-$SCRIPT_DIR/../outputs}"
TASKS_PER_GPU=1
PY="${PYTHON:-python}"

cd "$REPO"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
unset LR_SCHEME || true   # Use the default learning-rate sampler.

run_cell () {
  local NAME=$1 DATASET=$2 DATA=$3 CFG=$4 EPOCHS=$5 NHP=$6 NSTEPS=$7
  local OUT="$SAVE_ROOT/origin-dmb-$NAME"
  echo ""
  echo "############ $NAME  ->  $OUT"
  mkdir -p "$OUT"
  local CFG_PATH="$OUT/hparams.json"
  "$PY" "$SCRIPT_DIR/config_profiles.py" --profile "$CFG" --output "$CFG_PATH"

  "$PY" -m domainbed.scripts.sweep delete_incomplete \
      --data_dir "$DATA" \
      --command_launcher multi_task_multi_gpu \
      --algorithms ERM \
      --datasets "$DATASET" \
      --n_hparams $NHP \
      --n_trials 3 \
      --train_test \
      --epochs $EPOCHS \
      --n_steps $NSTEPS \
      --checkpoint_freq 50 \
      --hparams "$CFG_PATH" \
      --output_dir "$OUT" \
      --skip_confirmation \
      --num_task_per_gpu $TASKS_PER_GPU

  "$PY" -m domainbed.scripts.sweep launch \
      --data_dir "$DATA" \
      --command_launcher multi_task_multi_gpu \
      --algorithms ERM \
      --datasets "$DATASET" \
      --n_hparams $NHP \
      --n_trials 3 \
      --train_test \
      --epochs $EPOCHS \
      --n_steps $NSTEPS \
      --checkpoint_freq 50 \
      --hparams "$CFG_PATH" \
      --output_dir "$OUT" \
      --skip_confirmation \
      --num_task_per_gpu $TASKS_PER_GPU
}

run_cell tiny-convnet       TinyImageNet200 "$TINY_DATA"    origin_tiny_convnet.json       100 100 5000000000
run_cell tiny-resnet        TinyImageNet200 "$TINY_DATA"    origin_tiny_resnet.json        100 100 5000000000
run_cell imagenette-resnet  ImageNette      "$INETTE_DATA"  origin_imagenette_resnet.json  100 100 5000000000
run_cell imagenet-resnet    ImageNet        "$IMAGENET_DATA" origin_imagenet.json          300  20 50000000000

# Compare two independent output directories for the same ImageNette configuration.
run_cell imagenette-convnet   ImageNette    "$INETTE_DATA"  origin_imagenette.json         100 100 5000000000
run_cell imagenette-convnet-b ImageNette    "$INETTE_DATA"  origin_imagenette.json         100 100 5000000000

echo ""
echo "可选的结果比较命令"
echo "  python scripts/compare_to_reference.py --new_root $SAVE_ROOT"
echo "  python scripts/compare_two_runs.py \\"
echo "      --dir_a $SAVE_ROOT/origin-dmb-imagenette-convnet \\"
echo "      --dir_b $SAVE_ROOT/origin-dmb-imagenette-convnet-b"
