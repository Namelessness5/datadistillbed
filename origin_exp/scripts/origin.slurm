#!/bin/bash
# Resource requests are supplied by the submitting command.
set -euo pipefail
ROOT=${ORIGIN_ROOT:?Set ORIGIN_ROOT}
CODE=${ORIGIN_CODE:?Set ORIGIN_CODE}
PY=${PYTHON:-python}
export PYTHONPATH="$CODE/code"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset LR_SCHEME
MODE=${1:-worker}
KIND=${2:-conv}
STAGE=$(mktemp -d "${TMPDIR:-/tmp}/origin_${SLURM_JOB_ID}_XXXXXX")
export CIFAR_ROOT="$STAGE"
for DATASET in cifar10 cifar100; do
    tar -xf "$ROOT/datasets/${DATASET}_runtime.tar" -C "$STAGE"
    mkdir -p "$STAGE/$DATASET/train"
done
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
export ORIGIN_GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader)"
date -Is
if [ "$MODE" = pilot ]; then
    srun "$PY" "$CODE/scripts/origin_jobs.py" pilot --root "$ROOT" --data "$STAGE" --pilot-kind "$KIND"
else
    srun "$PY" "$CODE/scripts/origin_jobs.py" worker --root "$ROOT" --data "$STAGE" --index "$SLURM_ARRAY_TASK_ID"
fi
