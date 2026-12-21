#!/usr/bin/env bash
# Run two-epoch hard-label checks on ResNet-18 and NATS without a teacher.
# Set DD_BENCH_ROOT for data/distilled/<tag>/<name>.tar and DD_DATA_ROOT for test sets.
set -euo pipefail
ROOT=${DD_BENCH_ROOT:?set DD_BENCH_ROOT}; OUT=${1:-$ROOT/runs/smoke_n0}; CODE=$(cd "$(dirname "$0")/.." && pwd); mkdir -p "$OUT"
EXTRA=${DD_SMOKE_EXTRA:-}
PY=${DD_PYTHON:-python}                         # NATS requires xautodl
STAGE=${DD_STAGE_DIR:-$OUT/_inputs}; mkdir -p "$STAGE"
staged() {  # Extract each image folder once under $STAGE.
  local tag=$1 name=$2
  if [ ! -d "$STAGE/$name" ]; then
    local tmp; tmp=$(mktemp -d "$STAGE/.x_${name}_XXXX"); tar -xf "$ROOT/data/distilled/$tag/$name.tar" -C "$tmp"
    mv "$tmp/$name" "$STAGE/$name" 2>/dev/null || true; rm -rf "$tmp"
  fi
  echo "$STAGE/$name"
}
run() {  # name dataset data_dir cell_json extra...
  local name=$1 ds=$2 data=$3 cell=$4; shift 4
  echo "== $name"
  (cd "$CODE" && $PY -m domainbed.scripts.train --dataset "$ds" --data_dir "$data" --hparams "$cell" --hparams_seed 1 --trial_seed 0 --seed 1 \
     --epochs 2 --checkpoints 2 --output_dir "$OUT/$name" --train_workers 4 --eval_workers 4 $EXTRA "$@" > "$OUT/$name.log" 2>&1) || { tail -30 "$OUT/$name.log"; exit 1; }
  grep -q '"label_protocol": "hard"' "$OUT/$name/provenance.json" || { echo "not a hard-label run"; exit 1; }
  grep -q 'teacher_arch' "$OUT/$name/provenance.json" && { echo "a teacher was built"; exit 1; }
  grep -q 'lr schedule:' "$OUT/$name.log" && grep -q 'training set:' "$OUT/$name.log" && test -f "$OUT/$name/done" || { echo "missing log lines or done marker"; exit 1; }
  python - "$OUT/$name/results.jsonl" <<'PY'
import json, sys
l = [json.loads(x) for x in open(sys.argv[1])]; acc = l[-1]["env1_in_acc"]; print(f"   final test accuracy {acc:.4f} after {l[-1]['epoch']:g} epochs ({len(l)} checkpoints)")
PY
}
run cifar10_resnet_hard CIFAR10 "$(staged cifar10 CVDD_cifar10_ipc50)" "$CODE/tools/configs/hpo/example.json" --expected_train_size 500
run cifar100_resnet_hard CIFAR100 "$(staged cifar100 SRe2L_cifar100_ipc50)" "$CODE/tools/configs/hpo/example.json" --expected_train_size 5000
run tiny_resnet_hard TinyImageNet200 "$(staged tiny GVBSM_tiny_ipc50)" "$CODE/tools/configs/hpo/example.json" --expected_train_size 10000
run tiny_wmdd_hard TinyImageNet200 "$(staged tiny WMDD_tiny224_ipc50)" '{"model":"resnet","model_name":"low_res_resnet18","train_view_size":224,"student_input_size":64}' --expected_train_size 10000 --skip_train_eval
run nats_cifar10_hard CIFAR10 "$(staged cifar10 DC_cifar10_ipc50)" "$CODE/tools/configs/nats/example.json" --expected_train_size 500
run nats_cifar100_hard CIFAR100 "$(staged cifar100 SRe2L_cifar100_ipc50)" "$CODE/tools/configs/nats/example.json" --expected_train_size 5000
echo "all hard-label smoke checks passed: $OUT"
