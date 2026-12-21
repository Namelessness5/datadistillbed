#!/bin/bash
# Run ConvNet and ResNet-18 sweeps on CIFAR-10 and CIFAR-100.
# Set DATA_ROOT to the dataset directory. SAVE_ROOT overrides the output path.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$SCRIPT_DIR/../../origin_exp/code}"
DATA_ROOT="${DATA_ROOT:?Set DATA_ROOT to the dataset directory}"
SAVE_ROOT="${SAVE_ROOT:-$SCRIPT_DIR/../outputs}"
TASKS_PER_GPU=2
PY="${PYTHON:-python}"

cd "$REPO"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"

# Use the default learning-rate sampler.
unset LR_SCHEME || true

run_cell () {
  local NAME=$1 DATASET=$2 DATA=$3 CFG=$4
  local OUT="$SAVE_ROOT/origin-dmb-$NAME"
  echo ""
  echo "############ $NAME  ->  $OUT"
  mkdir -p "$OUT"
  local CFG_PATH="$OUT/hparams.json"
  "$PY" "$SCRIPT_DIR/config_profiles.py" --profile "$CFG" --output "$CFG_PATH"

  # Remove incomplete runs from this output directory before launching.
  "$PY" -m domainbed.scripts.sweep delete_incomplete \
      --data_dir "$DATA" \
      --command_launcher multi_task_multi_gpu \
      --algorithms ERM \
      --datasets "$DATASET" \
      --n_hparams 100 \
      --n_trials 3 \
      --train_test \
      --epochs 100 \
      --n_steps 5000000000 \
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
      --n_hparams 100 \
      --n_trials 3 \
      --train_test \
      --epochs 100 \
      --n_steps 5000000000 \
      --checkpoint_freq 50 \
      --hparams "$CFG_PATH" \
      --output_dir "$OUT" \
      --skip_confirmation \
      --num_task_per_gpu $TASKS_PER_GPU
}

run_cell cifar10          CIFAR10  "$DATA_ROOT/cifar10/train"  origin_cifar10.json
run_cell cifar100         CIFAR100 "$DATA_ROOT/cifar100/train" origin_cifar100.json
run_cell cifar10-resnet   CIFAR10  "$DATA_ROOT/cifar10/train"  origin_cifar10_resnet.json
run_cell cifar100-resnet  CIFAR100 "$DATA_ROOT/cifar100/train" origin_cifar100_resnet.json

echo ""
echo "可选的参考数据比较命令"
echo "  python scripts/compare_to_reference.py --new_root $SAVE_ROOT"
