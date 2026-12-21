#!/bin/bash
set -euo pipefail
ROOT=${EL2N50_ROOT:?}
CODE=${EL2N50_CODE:?}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
PY=${PYTHON:-python}
ORIGIN=${ORIGIN_ROOT:?Set ORIGIN_ROOT}
nvidia-smi --query-gpu=name,memory.total --format=csv
if [ "${1:-worker}" = pilot ]; then
    "$PY" "$CODE/scripts/score_el2n.py" --root "$ROOT" --origin "$ORIGIN" --index 0 --epochs 2 --pilot &
    PID_A=$!
    "$PY" "$CODE/scripts/score_el2n.py" --root "$ROOT" --origin "$ORIGIN" --index 30 --epochs 2 --pilot &
    PID_B=$!
    wait "$PID_A"
    wait "$PID_B"
else
    "$PY" "$CODE/scripts/score_el2n.py" --root "$ROOT" --origin "$ORIGIN" --index "$SLURM_ARRAY_TASK_ID"
fi
