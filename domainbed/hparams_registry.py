# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""Hyperparameter search spaces and fixed configuration defaults.

Candidate zero uses the defaults. Each sampled parameter has a separate random
stream derived from the configuration seed and parameter name.
"""
import numpy as np
from domainbed.lib import misc

# Knobs drawn at random; a configuration file that changes one of them overrides the search space
# (domainbed.config refuses that unless --allow_override is given, and records it).
SEARCHED = [
    "KD_temperature", "use_amp", "optim", "lr", "weight_decay", "scheduler", "use_warm_up",
    "warm_up_ratio", "lr_warmup_method", "batch_size", "no_bias_decay", "mix_type",
    "use_label_smoothing", "label_smoothing", "augment_type",
]

# Per-cell settings with their defaults (never drawn).
CELL_DEFAULTS = {
    "model": "convnet",               # convnet | ConvNetD4 | ConvNetD5 | resnet | nats
    "model_name": "convnet",          # for model=resnet: low_res_resnet18 (32 and 64 px) | resnet18 (224 px)
    "student_stem": "stride1",        # low_res_resnet18 only: stride1 | wmdd_official (3x3, stride 2, pad 3)
    "pretrained": False,
    "knowledge_distillation": False,  # the label protocol: False = hard labels, True = soft labels of the teacher
    "teacher_model_path": None,
    "teacher_arch": None,             # infer the architecture unless explicitly specified
    "teacher_stem": None,             # WMDD Tiny teacher: wmdd_official
    "teacher_input_size": 0,          # 0 = the teacher sees the training batch as it is
    "teacher_amp": False,             # teacher forward under fp16 autocast
    "teacher_chunk": 0,               # teacher forward in chunks of this many images
    "student_input_size": 0,          # 0 = the student sees the training batch as it is
    "train_view_size": 0,             # TinyImageNet200 only: augment at this size, test at 64
    "input_size": None,               # resolution of the dataset pipeline; None = the dataset's default
    "val_dir": None,                  # test-set folder override (ImageNet-family datasets)
    "momentum": 0.9,                  # sgd and rmsprop
    "momentum_decay": 0.004,          # nadam
    "class_balanced": False,
    "nonlinear_classifier": False,
    "label_protocol": None,           # hard | kd; derived from knowledge_distillation when absent
    "nats_bench_path": None,          # optional lookup table, then $NATS_BENCH_PATH, else generate topologies locally
    "normalize_stats": None,          # whose mean/std normalize the images; None = the dataset's own
}


def nats_hparams(hparams_seed, trial_seed):
    """Draw topology, DSA and Mixup together for either side of a CIFAR comparison.

    The default candidate bypasses all draws. Keep the original stream names and choice
    order, including the two None entries, to reproduce each subsequent candidate.
    """
    seed = misc.seed_hash(hparams_seed, trial_seed) if hparams_seed else 0

    def stream(name):
        return np.random.RandomState(misc.seed_hash(seed, name))

    dsa, mix = True, "mixup"
    ratio, method = 0.05, "linear"
    if hparams_seed != 0:
        dsa = stream("dsa_augment").choice([True, False])
        mix = stream("mix_type").choice(["mixup", None, None])
        # Retain the logged values even though warm-up is disabled.
        ratio = float(stream("warm_up_ratio").uniform(0.01, 0.2))
        method = str(stream("lr_warmup_method").choice(["linear", "constant"]))
    return dict(CELL_DEFAULTS, model="nats", NAS_seed=seed % 15625, normalize_stats="CIFAR10",
                augment_type="dsa" if dsa else "PadCropFlip", mix_type=mix,
                optim="sgd", lr=0.1, weight_decay=5e-4, batch_size=256, no_bias_decay=True,
                scheduler="cosineannealinglr", use_warm_up=False, warm_up_ratio=ratio, lr_warmup_method=method,
                use_amp=False, use_label_smoothing=False, label_smoothing=0.0, KD_temperature=20)


def _hparams(random_seed):
    """Global registry: name -> (default, random value drawn with the knob's own stream)."""
    hparams = {}

    def _hparam(name, default_val, random_val_fn):
        assert name not in hparams
        random_state = np.random.RandomState(misc.seed_hash(random_seed, name))
        hparams[name] = (default_val, random_val_fn(random_state))

    _hparam("KD_temperature", 5, lambda r: int(r.choice(list(range(1, 21)))))
    _hparam("use_amp", False, lambda r: bool(r.choice([True, False])))
    _hparam("optim", "adamw", lambda r: str(r.choice(["adam", "sgd", "asgd", "adamw", "nadam"])))
    _hparam("lr", 5e-3, lambda r: float(5 * 10 ** r.uniform(-5.0, -1.0)))
    _hparam("weight_decay", 1e-4, lambda r: float(10 ** r.uniform(-6.0, -2.0)))
    _hparam("scheduler", "cosineannealinglr",
            lambda r: str(r.choice(["steplr", "cosineannealinglr", "polynomiallr", "linearlr", "constant"])))
    _hparam("use_warm_up", True, lambda r: bool(r.choice([True, False])))
    _hparam("warm_up_ratio", 0.05, lambda r: float(r.uniform(0.01, 0.2)))
    _hparam("lr_warmup_method", "linear", lambda r: str(r.choice(["linear", "constant"])))
    _hparam("batch_size", 256, lambda r: int(2 ** r.uniform(7, 11)))
    _hparam("no_bias_decay", True, lambda r: bool(r.choice([True, False])))
    _hparam("mix_type", None, lambda r: r.choice(["mixup", "cutmix", "mixup_or_cutmix", None]))
    _hparam("use_label_smoothing", True, lambda r: bool(r.choice([True, False])))
    _hparam("label_smoothing", 0.2, lambda r: float(r.uniform(0.1, 0.5)))
    _hparam("augment_type", "none",
            lambda r: str(r.choice(["none", "dsa", "CropFlip", "AutoAug", "RandAugErasing"])))
    assert set(hparams) == set(SEARCHED)

    for k, v in CELL_DEFAULTS.items():
        hparams[k] = (v, v)
    return hparams


# ImageNet-specific settings for the default candidate only.
DATASET_DEFAULTS = {"ImageNet": dict(mix_type="mixup_or_cutmix", augment_type="RandAugErasing")}


def default_hparams(algorithm=None, dataset=None):
    """Return the default candidate for this dataset (hparams_seed 0)."""
    hp = {a: b for a, (b, c) in _hparams(0).items()}
    hp.update(DATASET_DEFAULTS.get(dataset, {}))
    return hp


def random_hparams(algorithm=None, dataset=None, seed=0):
    """The configuration drawn with the given configuration seed (misc.seed_hash(hparams_seed, trial_seed))."""
    if dataset is not None and seed == 0 and algorithm is not None and not isinstance(algorithm, str):
        raise TypeError("random_hparams(algorithm, dataset, seed)")
    return {a: c for a, (b, c) in _hparams(seed).items()}
