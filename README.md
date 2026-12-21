# DataDistillBed

DataDistillBed accompanies *In Search of Lost Consistency in Dataset Distillation*.
It measures how well distilled data preserve the ranking of models and training
configurations obtained on the full dataset.

## Setup

Run these commands from the repository root in a fresh Python environment.
Set the paths to the original datasets, the extracted collection and a working
directory for inputs and results.

```bash
python -m pip install -r requirements.in
export DD_DATA_ROOT="$HOME/datasets"
export DD_COLLECTION="$HOME/DatasetDistillationCollection"
export DD_BENCH_ROOT="$HOME/datadistillbed-work"
```

Under `DD_DATA_ROOT`, the evaluator looks for the torchvision roots `cifar10/`
and `cifar100/`, or the validation folders `tiny-imagenet/val/`, `imagenette2/val/`
and `imagenet/val/`. Use `--test_dir` to override the evaluation path.
In JSON files, `raw:`, `data:` and `root:` resolve under `$DD_DATA_ROOT`,
`$DD_BENCH_ROOT/data` and `$DD_BENCH_ROOT`, respectively.

## Train a model

Choose a group in `$DD_COLLECTION/index/groups.csv` and use a fresh folder
for each export. This example trains a ResNet-18 with hard labels on 500
CVDD images from CIFAR-10.

```bash
python tools/collection_to_folder.py --collection "$DD_COLLECTION" \
    --method CVDD --dataset CIFAR-10 --ipc 50 \
    --out "$DD_BENCH_ROOT/data/cifar10-demo"

python -m domainbed.scripts.train --dataset CIFAR10 \
    --data_dir "$DD_BENCH_ROOT/data/cifar10-demo" --expected_train_size 500 \
    --hparams tools/configs/hpo/example.json \
    --epochs 2 --checkpoints 2 --output_dir "$DD_BENCH_ROOT/runs/demo"
```

Use the group’s `row_count` for `--expected_train_size`. The last
`env1_in_acc` value in `results.jsonl` gives the final test accuracy.

Both the [HPO example](tools/configs/hpo/example.json) and the
[NAS example](tools/configs/nats/example.json) use hard labels.
For soft labels, set `knowledge_distillation` to `true` in a copy of the
example and point `teacher_model_path` to a local checkpoint. The loader
infers the ResNet-18 architecture from the weights. Set `teacher_arch` to
override it. For ImageNet, set `teacher_model_path` to `"official_resnet18"`
to use the torchvision weights cache.

For Tiny-ImageNet, check the teacher index before training or evaluation.

- For a first convolution with stride 2 and padding 3, set `teacher_stem` to
  `"wmdd_official"`, `train_view_size` to 224 and `student_input_size` to 64.
- For checkpoints in `wnids.txt` order, use the class index in the data README
  to reorder the classifier. Copy each row of `linear.weight` and `linear.bias`
  from `source_class_id` to `class_id` in a new checkpoint and load that copy.

## Compare rankings

Run the same search on distilled and full data. This short example uses
hyperparameter optimization (HPO). Each output directory should contain
runs from a single search. Use a fresh directory if you edit the config.

```bash
config=tools/configs/hpo/example.json
sweep() {
    python -m domainbed.scripts.sweep launch --dataset CIFAR10 \
        --data_dir "$1" --output_dir "$DD_BENCH_ROOT/runs/$2" \
        --hparams "$config" --n_hparams 40 --n_trials 1 --epochs 2 --checkpoints 1
}
sweep "$DD_BENCH_ROOT/data/cifar10-demo" distilled
sweep "$DD_DATA_ROOT/cifar10" full

python -m domainbed.analysis.consistency \
    --distilled "$DD_BENCH_ROOT/runs/distilled" \
    --full "$DD_BENCH_ROOT/runs/full"
```

For neural architecture search (NAS) on CIFAR, run
`python -m pip install --no-deps xautodl==1.0.0` after installing the main dependencies.
Set `config=tools/configs/nats/example.json` and use fresh output directories.

The code generates the NATS-Bench topologies locally. Matching seeds select
the same topology, DSA setting and Mixup setting on both sides. Use hard
labels for the full-data runs.

For each trial, we compute Spearman’s ρ within each combination of DSA and
Mixup, then weight the correlations by the number of matched candidates.

## Additional experiments

- **ImageNet.** Set `IMAGENET_VAL` to the validation folder and run
  `bash tools/prepare_case_study_data.sh` with GNU tar. Extract the archives under
  `$DD_BENCH_ROOT/data/case_studies/` for local runs. Use the
  [EfficientNet](case_studies/eff/run_scaling_grid.py) or
  [ConvNeXt](case_studies/ConvNextRoadmap/run_roadmap.py) launcher. Pass
  the extracted training folder as `--data_path`.
  For ConvNeXt, run `python -m pip install -r environment/convnext.in`
  in a separate Python 3.9 environment. 
- **Slurm.** For the [grid launcher](case_studies/slurm/submit_grids.sh),
  set `DD_ACCOUNT`, `DD_PARTITION` and the interpreter path for each case
  study (`DD_PYTHON` for EfficientNet and `DD_CNX_PYTHON` for ConvNeXt).
- **Baselines.** [Origin and subset selection](origin_exp/scripts/) and the
  [extended baselines](origin_exp_new/scripts/) share `origin_exp/code/`.
  Set `DATA_ROOT` and `SAVE_ROOT` for training inputs and outputs.
  Use a fresh output directory for each sweep.
  For comparisons, supply your own reference CSVs using the
  [original](origin_exp/reference/schema.json) or
  [extended](origin_exp_new/reference/schema.json) schema.

The tests `tests/test_analysis.py`, `tests/test_nats_training.py` and
`tests/test_case_study_tools.py` run without external data.

## Attribution

The training and evaluation code builds on
[DomainBed](https://github.com/facebookresearch/DomainBed),
[Dataset Condensation](https://github.com/VICO-UoE/DatasetCondensation)
and [MTT](https://github.com/GeorgeCazenavette/mtt-distillation).
The teacher loader uses the [WMDD](https://github.com/Liu-Hy/WMDD)
ResNet implementation. The ImageNet case studies adapt
[EfficientNet-PyTorch](https://github.com/lukemelas/EfficientNet-PyTorch)
and [ConvNeXt](https://github.com/facebookresearch/ConvNeXt).

For the distillation procedure, see the original
[SRe2L implementation](https://github.com/VILA-Lab/SRe2L).
The [license index](LICENSES/index.csv) lists the bundled third-party
licenses and the files they cover.
