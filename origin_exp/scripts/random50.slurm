#!/bin/bash
set -euo pipefail
ROOT=${RANDOM50_ROOT:?}
CODE=${RANDOM50_CODE:?}
PY=${PYTHON:-python}
export PYTHONPATH="$CODE/code"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset LR_SCHEME
MODE=${1:-worker}
STAGE=$(mktemp -d "${TMPDIR:-/tmp}/random50_${SLURM_JOB_ID}_XXXXXX")
tar -xf "$ROOT/datasets/runtime.tar" -C "$STAGE"
export CIFAR_ROOT="$STAGE/original"
for SUBSET in 0 1 2; do
    for DATASET in cifar10 cifar100; do
        mkdir -p "$STAGE/s$SUBSET/$DATASET/train"
    done
done
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
export RANDOM50_GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader)"
date -Is
if [ "$MODE" = pilot ]; then
    srun "$PY" "$CODE/scripts/random50_jobs.py" pilot --root "$ROOT" --data "$STAGE"
else
    srun "$PY" "$CODE/scripts/random50_jobs.py" worker --root "$ROOT" --data "$STAGE" --index "$SLURM_ARRAY_TASK_ID"
fi
