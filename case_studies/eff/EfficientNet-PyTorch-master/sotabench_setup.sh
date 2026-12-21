#!/usr/bin/env bash -x
# Modified for DataDistillBed.
# Optionally activate a locally supplied environment.
if [ -n "${VENV_DIR:-}" ]; then
    source "$VENV_DIR/bin/activate"
fi
PYTHON=${PYTHON:-"python"}
$PYTHON -m pip install torch
$PYTHON -m pip install torchvision
$PYTHON -m pip install scipy
