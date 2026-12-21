"""Offline checks for the NAS candidate generator, batch transforms and losses.

Run python tests/test_nats_training.py. The small stand-in networks need no CIFAR files or xautodl.
"""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from domainbed import algorithms, config, datasets  # noqa: E402

EXAMPLE = ROOT / "tools/configs/nats/example.json"


def test_nats_candidates():
    # A few draws from the original registry, including repeated candidate numbers across trials.
    samples = {(0, 1): (0, "dsa", "mixup"),
               (1, 0): (4432, "PadCropFlip", None),
               (3, 0): (4731, "PadCropFlip", "mixup"),
               (5, 0): (10890, "dsa", None),
               (3, 1): (6499, "dsa", "mixup"),
               (7, 2): (11192, "dsa", "mixup")}
    for (h, t), expected in samples.items():
        for dataset in ("CIFAR10", "CIFAR100"):
            hp, info = config.resolve(dataset, h, t, EXAMPLE, 2)
            config.assert_hard_label(hp)
            assert not info["overridden"] and hp["normalize_stats"] == "CIFAR10"
            assert (hp["NAS_seed"], hp["augment_type"], hp["mix_type"]) == expected
            train, test = datasets.get_transforms(*datasets.STATS[hp["normalize_stats"]], 32, hp["augment_type"], nats=True)
            prefix = [] if expected[1] == "dsa" else ["RandomCrop", "RandomHorizontalFlip"]
            assert [type(op).__name__ for op in train.transforms] == prefix + ["ToTensor", "Normalize"]
            assert [type(op).__name__ for op in test.transforms] == ["ToTensor", "Normalize"]


def test_topology_order():
    from domainbed.networks import _nats_topologies

    cells = _nats_topologies()
    assert len(cells) == len(set(cells)) == 15625
    assert cells[0] == "|avg_pool_3x3~0|+|nor_conv_1x1~0|skip_connect~1|+|nor_conv_1x1~0|skip_connect~1|skip_connect~2|"
    assert cells[4432] == "|avg_pool_3x3~0|+|nor_conv_1x1~0|none~1|+|skip_connect~0|none~1|nor_conv_1x1~2|"
    assert cells[-1] == "|nor_conv_1x1~0|+|none~0|nor_conv_1x1~1|+|none~0|nor_conv_1x1~1|nor_conv_1x1~2|"


def test_nats_dsa():
    # Synthetic reference moments from DiffAug, covering crop, scale and rotation in order.
    x = torch.linspace(-2, 2, 7 * 3 * 32 * 32).view(7, 3, 32, 32)
    for seed, mean, energy in [(0, -0.06980316, 0.62204885), (1, 0.14991920, 0.88420188), (3, 0.08126391, 0.80546325)]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        out = algorithms.nats_dsa(x)
        assert out.is_contiguous()
        np.testing.assert_allclose([out.mean().item(), out.square().mean().item()], [mean, energy], atol=1e-6)


def test_nats_update():
    x = torch.randn(5, 3, 32, 32)
    y = torch.arange(len(x))
    for kd in (False, True):
        spec = json.dumps(dict(model="nats", knowledge_distillation=True, teacher_model_path="test.pt")) if kd else EXAMPLE
        hp, _ = config.resolve("CIFAR10", 0, 0, spec, epochs=2)
        student = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 10))
        student.n_outputs = 10
        teacher = nn.Sequential(nn.BatchNorm2d(3), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 10))
        teacher.requires_grad_(False).eval()
        with patch.object(algorithms.networks, "Featurizer", return_value=student), \
             patch.object(algorithms.teachers, "load_teacher", return_value=(teacher, "test")):
            model = algorithms.ERM((3, 32, 32), 10, 1, hp)
        model.eval().train()
        torch.manual_seed(1)
        np.random.seed(1)
        batch = algorithms.nats_dsa(x)
        perm, lam = torch.randperm(len(x)), np.random.beta(0.8, 0.8)
        mixed = lam * batch + (1 - lam) * batch[perm]
        with torch.no_grad():
            if kd:
                assert not teacher.training and model.T == 20
                expected = 20 ** 2 * F.kl_div(F.log_softmax(student(mixed) / 20, dim=1),
                                              F.softmax(teacher(mixed) / 20, dim=1), reduction="batchmean")
            else:
                targets = F.one_hot(y, 10).float()
                expected = F.cross_entropy(student(mixed), lam * targets + (1 - lam) * targets[perm])
        torch.manual_seed(1)
        np.random.seed(1)
        with patch.object(algorithms, "device", torch.device("cpu")):
            loss = model.update(x, y)["loss"]
        np.testing.assert_allclose(loss, expected.item(), atol=1e-7)
        model.check_teacher()
        model.update_scheduler()
        np.testing.assert_allclose(model.current_lr(), hp["lr"] / 2)


if __name__ == "__main__":
    test_nats_candidates()
    test_topology_order()
    test_nats_dsa()
    test_nats_update()
    print("OK")
