#!/bin/bash
set -euo pipefail
ROOT=${EL2N50_ROOT:?}
CODE=${EL2N50_CODE:?}
PY=${PYTHON:-python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$CODE/code"
unset LR_SCHEME
if [ ! -f "$ROOT/metadata/datasets.json" ]; then
    "$PY" "$CODE/scripts/prepare_el2n50.py" --root "$ROOT" --origin "${ORIGIN_ROOT:?Set ORIGIN_ROOT}"
fi
"$PY" "$CODE/scripts/verify_el2n50.py" --root "$ROOT"
"$PY" "$CODE/scripts/el2n50_jobs.py" manifest --root "$ROOT"
bash "$CODE/scripts/el2n50.slurm" pilot
"$PY" "$CODE/scripts/submit_el2n50.py" --root "$ROOT" --account "${SLURM_ACCOUNT:?Set SLURM_ACCOUNT}" --partition "${SLURM_PARTITION:?Set SLURM_PARTITION}" --submit
