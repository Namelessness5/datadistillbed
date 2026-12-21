#!/bin/bash
set -euo pipefail
ROOT=${ORIGIN_ROOT:?Set ORIGIN_ROOT}
PY=${PYTHON:-python}
"$PY" "${ORIGIN_CODE:?Set ORIGIN_CODE}/scripts/origin_jobs.py" audit --root "$ROOT" > "$ROOT/comparison.txt"
cat "$ROOT/comparison.txt"
