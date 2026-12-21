#!/bin/bash
set -euo pipefail
ROOT=${RANDOM50_ROOT:?}
CODE=${RANDOM50_CODE:?}
"${PYTHON:-python}" "$CODE/scripts/collect_random50.py" --root "$ROOT" --require-finished
if [ -f "$ROOT/metadata/epoch_comparison.json" ]; then
    "${PYTHON:-python}" "$CODE/scripts/compare_random50_epochs.py" --root "$ROOT"
fi
