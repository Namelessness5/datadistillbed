#!/usr/bin/env bash
# Train a CIFAR-10 ResNet-18 with the HPO example.
#   DATA_DIR=/path/to/distilled/folder DD_DATA_ROOT=/path/to/real/datasets bash dmb_main.sh [extra trainer arguments]
set -euo pipefail
DATA_DIR=${DATA_DIR:-./data/CVDD_cifar10_ipc50}
OUTPUT_DIR=${OUTPUT_DIR:-./outputs/example}
python -m domainbed.scripts.train --dataset CIFAR10 --data_dir "$DATA_DIR" --hparams tools/configs/hpo/example.json \
  --hparams_seed 0 --trial_seed 0 --seed 0 --epochs 10 --checkpoints 2 --output_dir "$OUTPUT_DIR" "$@"
