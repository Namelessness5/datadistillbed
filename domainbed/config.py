"""Resolve a run's hyperparameters from its model, seeds and optional JSON overrides.

Overriding sampled parameters requires allow_override. The returned metadata
records overrides, mapped keys and ignored keys.
"""
import json
import os
import warnings

import numpy as np

from domainbed import hparams_registry
from domainbed.lib import misc

# Recognized for compatibility and reported in the run metadata.
IGNORED_KEYS = {
    "use_weight_decay": "weight decay is controlled by weight_decay",
    "lr_warmup_epochs": "derived field; the milestone is recomputed from warm_up_ratio (domainbed.lib.schedule)",
    "lr_scheme": "the registry samples lr directly",
    "lr_log_multiplier": "see lr_scheme",
    "data_workers": "DataLoader setting, not a protocol key (use --train_workers)",
    "eval_workers": "DataLoader setting, not a protocol key (use --eval_workers)",
    "tiny224": "the Tiny-ImageNet student uses 64 px inputs",
    "teacher_frozen_eval": "the teacher is always frozen in eval mode",
    "data_augmentation": "use augment_type",
    "resnet18": "unused in NATS",
    "resnet_dropout": "unused in NATS",
    "epochs": "set from --epochs",
    "dataset": "set from --dataset",
}
# keys of older configurations that encoded a protocol choice; mapped onto their replacement BEFORE the ignored keys are dropped
MAPPED_KEYS = ("imagenette128", "dsa_augment", "use_NAS_model")
DATASET_DEFAULT_SIZE = {"CIFAR10": 32, "CIFAR100": 32, "TinyImageNet200": 64, "ImageNet": 224}
DATASET_CLASSES = {"CIFAR10": 10, "CIFAR100": 100, "TinyImageNet200": 200, "ImageNette": 10, "ImageNet": 1000}


class ConfigError(ValueError):
    pass


def _py(v):
    if isinstance(v, np.generic):
        return v.item()
    return v


def resolve_path(spec):
    """Resolve data: and root: under DD_BENCH_ROOT and raw: under DD_DATA_ROOT."""
    if not isinstance(spec, str):
        return spec
    for prefix, env, sub in (("data:", "DD_BENCH_ROOT", "data"), ("raw:", "DD_DATA_ROOT", ""), ("root:", "DD_BENCH_ROOT", "")):
        if spec.startswith(prefix):
            base = os.environ.get(env)
            if not base:
                raise ConfigError(f"{spec}: set {env} to resolve the {prefix} prefix")
            return os.path.join(base, sub, spec[len(prefix):]) if sub else os.path.join(base, spec[len(prefix):])
    return spec


def load_file(spec):
    """A path to a JSON file, or inline JSON text."""
    if spec is None:
        return {}
    spec = str(spec)
    if spec.strip().startswith("{"):
        return json.loads(spec)
    if not os.path.exists(spec):
        raise ConfigError(f"configuration file not found: {spec}")
    with open(spec) as f:
        return json.load(f)


def _map_legacy(file_hp, notes):
    """Keys of older configurations that encoded a protocol choice: mapped onto their replacement."""
    hp = dict(file_hp)
    if hp.pop("imagenette128", False):
        hp.setdefault("input_size", 128); notes.append("imagenette128=true mapped to input_size=128")
    elif "imagenette128" in file_hp:
        notes.append("imagenette128=false dropped")
    if "dsa_augment" in hp:
        dsa = hp.pop("dsa_augment")
        if dsa:
            if hp.get("augment_type", "dsa") != "dsa":
                raise ConfigError("dsa_augment=true contradicts augment_type=%r" % hp["augment_type"])
            hp["augment_type"] = "dsa"; notes.append("dsa_augment=true mapped to augment_type=dsa")
        elif hp.get("augment_type") == "dsa":
            raise ConfigError("dsa_augment=false contradicts augment_type=dsa")
        elif "augment_type" not in hp and file_hp.get("data_augmentation", True):
            hp["augment_type"] = "PadCropFlip"; notes.append("crop-and-flip mapped to augment_type=PadCropFlip")
    if "use_NAS_model" in hp:
        if hp.pop("use_NAS_model"):
            hp["model"] = "nats"; notes.append("use_NAS_model=true mapped to model=nats")
        else:
            notes.append("use_NAS_model=false dropped")
    return hp


def resolve(dataset, hparams_seed, trial_seed, hparams_spec=None, epochs=None, allow_override=False, resolution=None):
    """Return (hparams, info). `info` records overridden, ignored and mapped keys for the run's provenance."""
    notes, ignored = [], []
    file_hp = _map_legacy(load_file(hparams_spec), notes)
    searched = hparams_registry.SEARCHED
    if file_hp.get("model") == "nats":
        if dataset not in ("CIFAR10", "CIFAR100"):
            raise ConfigError("NATS requires CIFAR10 or CIFAR100")
        base = hparams_registry.nats_hparams(hparams_seed, trial_seed)
        searched = searched + ["NAS_seed", "normalize_stats"]
    elif hparams_seed == 0:
        base = hparams_registry.default_hparams(dataset=dataset)
    else:
        base = hparams_registry.random_hparams(seed=misc.seed_hash(hparams_seed, trial_seed))
    base = {k: _py(v) for k, v in base.items()}
    for k in list(file_hp):
        if k in IGNORED_KEYS:
            ignored.append(k); file_hp.pop(k)
    unknown = sorted(set(file_hp) - set(base))
    if unknown:
        raise ConfigError(f"unknown configuration keys {unknown}; known keys: {sorted(base)}; "
                          f"ignored legacy keys: {sorted(IGNORED_KEYS)}")
    overridden = {k: (base[k], file_hp[k]) for k in searched if k in file_hp and file_hp[k] != base[k]}
    if overridden and not allow_override:
        raise ConfigError("the configuration file changes searched knobs of configuration seed "
                          f"({hparams_seed}, {trial_seed}): {overridden}. Pass --allow_override to pin them "
                          "and record the changes.")
    if overridden:
        warnings.warn(f"OVERRIDE of searched knobs (recorded in provenance): {overridden}")
    hp = dict(base)
    hp.update(file_hp)
    hp["dataset"] = dataset
    for k in ("teacher_model_path", "val_dir", "nats_bench_path"):
        hp[k] = resolve_path(hp.get(k))
    if epochs is not None:
        hp["epochs"] = int(epochs)

    # ---- protocol identity
    kd = bool(hp["knowledge_distillation"])
    if kd and not hp.get("teacher_model_path"):
        raise ConfigError("knowledge_distillation is true but teacher_model_path is empty")
    if not kd and hp.get("teacher_model_path"):
        raise ConfigError("teacher_model_path is set but knowledge_distillation is false: a teacher path without the "
                          "flag is not allowed (set knowledge_distillation true, or drop the path)")
    if kd and "KD_temperature" not in file_hp and (hparams_seed == 0 or hp["model"] == "nats"):
        notes.append(f"KD_temperature taken from the registry default ({hp['KD_temperature']})")
    protocol = "kd" if kd else "hard"
    if hp.get("label_protocol") not in (None, protocol):
        raise ConfigError(f"label_protocol={hp['label_protocol']!r} contradicts knowledge_distillation={kd}")
    hp["label_protocol"] = protocol

    # ---- model keys
    if hp["model"] not in ("convnet", "ConvNetD4", "ConvNetD5", "resnet", "nats"):
        raise ConfigError(f"unknown model {hp['model']!r}")
    if hp["model"] == "resnet" and hp["model_name"] not in ("low_res_resnet18", "resnet18", "resnet50"):
        raise ConfigError(f"unknown model_name {hp['model_name']!r} for model=resnet")
    if hp["student_stem"] not in ("stride1", "wmdd_official"):
        raise ConfigError(f"unknown student_stem {hp['student_stem']!r}")
    hp["use_NAS_model"] = hp["model"] == "nats"
    if hp["use_NAS_model"]:
        if type(hp["NAS_seed"]) is not int or not 0 <= hp["NAS_seed"] < 15625:
            raise ConfigError("NAS_seed must be a topology index in 0..15624")
        if hp["augment_type"] not in ("dsa", "PadCropFlip") or hp["mix_type"] not in (None, "mixup"):
            raise ConfigError("NATS supports dsa or PadCropFlip, with or without mixup")

    # ---- resolution
    if resolution is not None:
        if hp.get("input_size") not in (None, int(resolution)):
            raise ConfigError(f"--resolution {resolution} contradicts input_size={hp['input_size']} of the file")
        hp["input_size"] = int(resolution)
    if hp.get("input_size") is None:
        if dataset == "ImageNette":
            raise ConfigError("ImageNette needs an explicit resolution (128 for the ConvNet cells, 224 for the "
                              "ResNet-18 cells): pass --resolution or set input_size in the configuration file")
        hp["input_size"] = DATASET_DEFAULT_SIZE.get(dataset)
    if dataset == "TinyImageNet200" and hp["input_size"] != 64:
        raise ConfigError("Tiny-ImageNet is trained and tested at 64 px (train_view_size sets the augmentation view)")
    if dataset in ("CIFAR10", "CIFAR100") and hp["input_size"] != 32:
        raise ConfigError("CIFAR is trained and tested at 32 px")
    if hp.get("normalize_stats") is not None and hp["normalize_stats"] not in DATASET_CLASSES:
        raise ConfigError(f"normalize_stats must name a dataset whose statistics to use, got {hp['normalize_stats']!r}")
    for k in ("teacher_input_size", "teacher_chunk", "student_input_size", "train_view_size"):
        hp[k] = int(hp.get(k) or 0)
    if hp["train_view_size"] and dataset != "TinyImageNet200":
        raise ConfigError("train_view_size is a Tiny-ImageNet key")
    if hp["teacher_chunk"] and not kd:
        raise ConfigError("teacher_chunk without knowledge distillation")
    if hp["augment_type"] not in ("none", "dsa", "CropFlip", "AutoAug", "RandAugErasing", "PadCropFlip"):
        raise ConfigError(f"unknown augment_type {hp['augment_type']!r}")
    if hp["mix_type"] not in (None, "mixup", "cutmix", "mixup_or_cutmix"):
        raise ConfigError(f"unknown mix_type {hp['mix_type']!r}")
    if hp["lr_warmup_method"] not in ("linear", "constant"):
        raise ConfigError(f"unknown lr_warmup_method {hp['lr_warmup_method']!r}")
    info = dict(overridden={k: {"sampled": a, "file": b} for k, (a, b) in overridden.items()},
                ignored_keys=sorted(ignored), notes=notes, label_protocol=protocol)
    return hp, info


def assert_hard_label(hp):
    """What a hard-label configuration must satisfy; used by the launchers before a run starts."""
    if hp["label_protocol"] != "hard" or hp["knowledge_distillation"] or hp.get("teacher_model_path"):
        raise ConfigError("not a hard-label configuration: %s" % {k: hp.get(k) for k in ("label_protocol", "knowledge_distillation", "teacher_model_path")})
