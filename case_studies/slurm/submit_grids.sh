#!/usr/bin/env bash
# Submit one Slurm job per case-study configuration.
# Usage: bash submit_grids.sh convnext|eff <series> hard|kd [stages_or_configs]
# Set DD_BENCH_ROOT, DD_ACCOUNT and DD_PARTITION. Set IMAGENET_TRAIN for full data.
# Use DD_CNX_PYTHON for ConvNeXt (environment/convnext.in) or DD_PYTHON for EfficientNet.
# DD_TIME sets the job limit. DD_MICRO_BATCH overrides the ConvNeXt micro-batch.
set -euo pipefail
kind=$1; series=$2; protocol=$3; sel=${4:-all}
ROOT=${DD_BENCH_ROOT:?}; CODE=$(cd "$(dirname "$0")/../.." && pwd); OUT=$ROOT/runs/case_studies
ACC=${DD_ACCOUNT:?set DD_ACCOUNT (the Slurm account)}; PART=${DD_PARTITION:?set DD_PARTITION (a GPU partition)}; LOG=$ROOT/logs; mkdir -p "$LOG"
if [ "$series" = full ]; then data=${IMAGENET_TRAIN:?set IMAGENET_TRAIN for the full-data series}; else data=$ROOT/data/case_studies/${series}_imagenet_ipc50.tar; fi
val=${IMAGENET_VAL_TAR:-$ROOT/data/case_studies/imagenet_val.tar}
for f in "$data" "$val"; do [ -e "$f" ] || { echo "input missing: $f (tools/prepare_case_study_data.sh)"; exit 1; }; done
export TORCH_HOME=${TORCH_HOME:-$ROOT/data/torch_home}     # Teacher weight cache for KD
SUB="sbatch --account=$ACC --partition=$PART --gres=gpu:1 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=96g --time=${DD_TIME:-24:00:00} --export=ALL --job-name=cs_${kind}_${series}_${protocol} --output=$LOG/cs_%x_%j.out --wrap"
PREFIX="bash $CODE/case_studies/slurm/stage_and_run.sh"
if [ "$kind" = convnext ]; then
  extra=""; if [ "$series" = WMDD ] && [ "$sel" = all ]; then extra="--extra_stages convnext_tiny_official"; fi
  python "$CODE/case_studies/ConvNextRoadmap/run_roadmap.py" --series "$series" --protocol "$protocol" --stages "$sel" $extra --data_path "$data" --eval_data_path "$val" \
     --out_dir "$OUT/convnext" --python "${DD_CNX_PYTHON:?set DD_CNX_PYTHON (python with torch 1.8 and timm 0.3.2)}" --eval_every 25 --num_workers 16 \
     ${DD_MICRO_BATCH:+--micro_batch "$DD_MICRO_BATCH"} --skip_done --run_prefix "$PREFIX" --submit "$SUB"
else
  python "$CODE/case_studies/eff/run_scaling_grid.py" --series "$series" --protocol "$protocol" --configs "$([ "$sel" = all ] && echo C1,C2,C3,C4,C5,C6,C7,C8 || echo "$sel")" --data_path "$data" --val_path "$val" \
     --out_dir "$OUT/eff" --workers 16 --python "${DD_PYTHON:?set DD_PYTHON for EfficientNet}" --skip_done --run_prefix "$PREFIX" --submit "$SUB"
fi
