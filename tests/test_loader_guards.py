"""The loader guards (domainbed.datasets) and the configuration resolver (domainbed.config) must fail loudly.

    python tests/test_loader_guards.py      (needs DD_DATA_ROOT with the CIFAR-10 test set)
"""
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from domainbed import config, datasets, teachers   # noqa: E402

DATA_ROOT = os.environ.get("DD_DATA_ROOT")
if not DATA_ROOT:
    raise SystemExit("set DD_DATA_ROOT (the real datasets: cifar10/ with the CIFAR-10 test set)")


def folder(root, n_classes=10, per_class=1, names=None):
    from PIL import Image
    for c in range(n_classes):
        d = os.path.join(root, names[c] if names else f"new{c:03d}"); os.makedirs(d, exist_ok=True)
        for j in range(per_class):
            Image.fromarray(np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)).save(os.path.join(d, f"i{j}.png"))
    return root


def expect(exc, fn, what):
    try:
        fn()
    except exc as e:
        print(f"  ok: {what}: {type(e).__name__}: {str(e)[:110]}")
        return
    raise AssertionError(f"{what}: no error raised")


def main():
    for k, projection, head, expected in (
        (7, "downsample.0", "fc", "torchvision_resnet18"),
        (3, "downsample.0", "fc", "sre2l_resnet18"),
        (7, "downsample.conv", "fc", "wmdd_resnet18"),
        (3, "downsample.conv", "fc", "wmdd_resnet18_tiny"),
        (3, "shortcut.0", "linear", "cvdd_resnet18"),
    ):
        state = {"conv1.weight": torch.empty(64, 3, k, k), f"{head}.weight": torch.empty(0),
                 f"layer2.0.{projection}.weight": torch.empty(0)}
        assert teachers._resnet_arch(state, "sre2l_resnet18") == expected
    tmp = tempfile.mkdtemp(prefix="dd_guards_")
    hp = dict(augment_type="none", input_size=32, train_view_size=0)
    good = folder(os.path.join(tmp, "good"))
    ds = datasets.CIFAR10(good, [1], hp)
    assert len(ds[0]) == 10 and ds[1].classes[0] == "airplane"
    print("  ok: a correct folder loads (10 images, test set classes in order)")
    expect(datasets.DataError, lambda: datasets.CIFAR10(os.path.join(tmp, "typo_cifar10_ipc50"), [1], hp), "typo path (does not exist)")
    expect(datasets.DataError, lambda: datasets.CIFAR10(os.path.join(tmp, "x.pt"), [1], hp), "tensor file")
    expect(datasets.DataError, lambda: datasets.CIFAR10(folder(os.path.join(tmp, "nine"), 9), [1], hp), "missing class folder")
    expect(datasets.DataError, lambda: datasets.CIFAR10(good, [1], hp, expected_train_size=500), "wrong image count")
    bad_names = folder(os.path.join(tmp, "names"), names=[f"class{c}" for c in [0, 1, 10, 11, 2, 3, 4, 5, 6, 7]])
    expect(datasets.DataError, lambda: datasets.CIFAR10(bad_names, [1], hp), "class folders not in label order")
    # a directory whose name is the dataset tag but is not a torchvision root is NOT silently downloaded into:
    # the torchvision root must be named exactly cifar10 (here `cifar10` next to a distilled set is intended)
    named = folder(os.path.join(tmp, "cifar10_fake_ipc1"))
    assert len(datasets.CIFAR10(named, [1], hp)[0]) == 10, "a distilled folder whose name merely contains cifar10 loads as a folder"
    print("  ok: a folder named *cifar10* is a distilled set, not the full training set")
    expect(datasets.DataError, lambda: datasets.ImageNette(good, [1], dict(hp, input_size=None)), "ImageNette without a resolution")

    # configuration resolver
    expect(config.ConfigError, lambda: config.resolve("CIFAR10", 3, 0, json.dumps(dict(lr=0.5)), 10), "a searched knob pinned without --allow_override")
    hp2, info = config.resolve("CIFAR10", 3, 0, json.dumps(dict(lr=0.5)), 10, allow_override=True)
    assert hp2["lr"] == 0.5 and "lr" in info["overridden"]; print("  ok: --allow_override records the pinned knob", info["overridden"])
    expect(config.ConfigError, lambda: config.resolve("CIFAR10", 3, 0, json.dumps(dict(teacher_model_path="x.pth")), 10), "teacher path without the flag")
    expect(config.ConfigError, lambda: config.resolve("CIFAR10", 3, 0, json.dumps(dict(knowledge_distillation=True)), 10), "flag without a teacher path")
    expect(config.ConfigError, lambda: config.resolve("CIFAR10", 3, 0, json.dumps(dict(no_such_key=1)), 10), "unknown key")
    expect(config.ConfigError, lambda: config.resolve("ImageNette", 3, 0, "{}", 10), "ImageNette without input_size")
    expect(config.ConfigError, lambda: config.resolve("CIFAR10", 3, 0, '{"model":"nats","mix_type":"cutmix"}',
                                                    10, allow_override=True), "NATS with CutMix")
    hp3, info3 = config.resolve("CIFAR10", 3, 0, json.dumps(dict(use_weight_decay=False, lr_warmup_epochs=17.5, imagenette128=False)), 10)
    assert set(info3["ignored_keys"]) == {"use_weight_decay", "lr_warmup_epochs"} and "lr_warmup_epochs" not in hp3
    print("  ok: legacy keys dropped:", info3["ignored_keys"], info3["notes"])
    configs = os.path.join(os.path.dirname(HERE), "tools", "configs")
    hp4, _ = config.resolve("CIFAR10", 0, 0, os.path.join(configs, "nats", "example.json"), 10)
    assert hp4["label_protocol"] == "hard" and hp4["use_NAS_model"] and hp4["NAS_seed"] == 0
    legacy = json.dumps(dict(use_NAS_model=True, mix_type=None, dsa_augment=False, data_augmentation=True))
    hp5, _ = config.resolve("CIFAR10", 7, 2, legacy, 10, allow_override=True)
    assert hp5["model"] == "nats" and hp5["augment_type"] == "PadCropFlip" and hp5["mix_type"] is None
    assert 0 <= hp5["NAS_seed"] < 15625
    # Exercise both ImageNet label protocols without needing a stored experiment configuration.
    for kd in (False, True):
        cell = json.dumps(dict(model="resnet", model_name="resnet18", use_amp=True, knowledge_distillation=kd,
                               teacher_model_path="official_resnet18" if kd else None))
        for h in range(20):
            for trial in range(3):
                hp, _ = config.resolve("ImageNet", h, trial, cell, 300, allow_override=True)
                assert hp["use_amp"] is True
                if h == 0:
                    assert (hp["mix_type"], hp["augment_type"]) == ("mixup_or_cutmix", "RandAugErasing")
    hpc, _ = config.resolve("CIFAR10", 0, 0, os.path.join(configs, "hpo", "example.json"), 10)
    assert hpc["mix_type"] is None and hpc["augment_type"] == "none" and hpc["model"] == "resnet"
    for trial in range(3):
        hp8, _ = config.resolve("CIFAR100", 0, trial, os.path.join(configs, "nats", "example.json"), 10)
        assert hp8["NAS_seed"] == 0 and hp8["normalize_stats"] == "CIFAR10"
    ds8 = datasets.CIFAR100(folder(os.path.join(tmp, "good100"), 100), [1], hp8)
    norm = [t_ for t_ in ds8[1].transform.transforms if type(t_).__name__ == "Normalize"][0]
    assert tuple(norm.mean) == datasets.STATS["CIFAR10"][0], norm.mean
    print("  ok: NATS: topology 0 for the default candidate, CIFAR-10 statistics on CIFAR-100")
    shutil.rmtree(tmp, ignore_errors=True)
    print("OK")


if __name__ == "__main__":
    main()
