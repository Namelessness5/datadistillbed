#!/bin/bash
set -euo pipefail
ROOT=${EL2N50_ROOT:?}
CODE=${EL2N50_CODE:?}
"${PYTHON:-python}" "$CODE/scripts/collect_el2n50.py" --root "$ROOT" --require-finished
"${PYTHON:-python}" "$CODE/scripts/compare_el2n_baselines.py" --root "$ROOT"
