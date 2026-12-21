"""Compare CIFAR-10 CPU training with a V2 checkout.

Set DD_V2_CHECKOUT, DD_DATA_ROOT and DD_TEST_TEACHER. Check learning rates,
losses and final weights while varying CutMix weighting and teacher mode.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RELEASE = os.path.dirname(HERE)
V2 = os.environ.get("DD_V2_CHECKOUT")
DATA_ROOT = os.environ.get("DD_DATA_ROOT")
TEACHER = os.environ.get("DD_TEST_TEACHER")


def require(**values):
    """Stop with a message when a required environment variable is unset."""
    missing = [k for k, v in values.items() if not v]
    if missing:
        raise SystemExit("set " + ", ".join(missing))


def make_ipc1_folder(root):
    """One CIFAR-10 training image per class, as PNG class folders new000..new009."""
    require(DD_DATA_ROOT=DATA_ROOT)
    import torchvision
    from PIL import Image
    if os.path.isdir(root) and len(os.listdir(root)) == 10:
        return root
    ds = torchvision.datasets.CIFAR10(os.path.join(DATA_ROOT, "cifar10"), train=True, download=False)
    t = np.array(ds.targets)
    for c in range(10):
        d = os.path.join(root, f"new{c:03d}"); os.makedirs(d, exist_ok=True)
        i = int(np.where(t == c)[0][0]); Image.fromarray(ds.data[i]).save(os.path.join(d, f"img{i:05d}.png"))
    return root


def find_seed(pred, start=1):
    sys.path.insert(0, RELEASE)
    from domainbed import hparams_registry
    from domainbed.lib import misc
    for h in range(start, 3000):
        hp = hparams_registry.random_hparams(seed=misc.seed_hash(h, 0))
        if pred(hp):
            return h
    raise RuntimeError("no seed satisfies the predicate")


def run(codebase, cell, hseed, out, extra=()):
    cwd = V2 if codebase == "v2" else RELEASE
    cmd = [sys.executable, os.path.join(HERE, "regression", "driver.py"), "--codebase", codebase, "--data_dir", DATA,
           "--cell", cell, "--hparams_seed", str(hseed), "--seed", "7", "--epochs", "5", "--out", out, *extra]
    env = dict(os.environ, DD_DATA_ROOT=DATA_ROOT, OMP_NUM_THREADS="8", PYTHONPATH=cwd)
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{codebase} driver failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    print(r.stdout.strip().splitlines()[-1])
    return torch.load(out, weights_only=False)


def same_weights(a, b, atol=1e-6):
    keys = set(a["state"]) & set(b["state"])
    assert keys, "no common parameters"
    return all(torch.allclose(a["state"][k].float(), b["state"][k].float(), atol=atol, rtol=1e-5) for k in keys)


def compare(a, b, what, expect_same):
    assert a["hparams"] == b["hparams"], f"the two registries sampled different vectors: {a['hparams']} vs {b['hparams']}"
    same_lr = np.allclose(a["lrs"], b["lrs"], rtol=1e-9)
    same_loss = np.allclose(a["losses"], b["losses"], rtol=1e-5, atol=1e-7)
    same_w = same_weights(a, b)
    print(f"  {what}: lrs {'same' if same_lr else 'DIFFER'}, losses {'same' if same_loss else 'DIFFER'}, weights {'same' if same_w else 'DIFFER'}")
    if expect_same:
        assert same_lr and same_loss and same_w, f"{what}: expected identical runs"
    else:
        assert same_lr and not (same_loss and same_w), f"{what}: expected the runs to differ in losses or weights but not in learning rates"


def main():
    require(DD_V2_CHECKOUT=V2, DD_DATA_ROOT=DATA_ROOT, DD_TEST_TEACHER=TEACHER)
    global DATA
    tmp = tempfile.mkdtemp(prefix="dd_regression_")
    DATA = make_ipc1_folder(os.path.join(tmp, "cifar10_ipc1"))
    cells = {
        "convnet_hard": dict(model="convnet", model_name="convnet", knowledge_distillation=False, teacher_model_path=None),
        "resnet_kd": dict(model="resnet", model_name="low_res_resnet18", knowledge_distillation=True, teacher_model_path=TEACHER),
    }
    paths = {}
    for name, c in cells.items():
        paths[name] = os.path.join(tmp, name + ".json"); json.dump(c, open(paths[name], "w"))
    light = lambda hp: hp["augment_type"] in ("none", "CropFlip") and hp["optim"] != "lbfgs"
    s_plain = find_seed(lambda hp: light(hp) and hp["mix_type"] is None and hp["use_warm_up"] and hp["scheduler"] == "cosineannealinglr")
    s_cutmix = find_seed(lambda hp: light(hp) and hp["mix_type"] == "cutmix")
    s_kd = find_seed(lambda hp: light(hp) and hp["mix_type"] is None and hp["batch_size"] <= 512)
    print(f"configuration seeds: plain {s_plain}, cutmix {s_cutmix}, kd {s_kd}")

    print("hard labels, no CutMix")
    v2 = run("v2", paths["convnet_hard"], s_plain, os.path.join(tmp, "v2_plain.pt"))
    rel = run("release", paths["convnet_hard"], s_plain, os.path.join(tmp, "rel_plain.pt"))
    compare(v2, rel, "v2 vs release", expect_same=True)

    print("hard labels, CutMix")
    v2 = run("v2", paths["convnet_hard"], s_cutmix, os.path.join(tmp, "v2_cm.pt"))
    rel = run("release", paths["convnet_hard"], s_cutmix, os.path.join(tmp, "rel_cm.pt"))
    rel_sampled = run("release", paths["convnet_hard"], s_cutmix, os.path.join(tmp, "rel_cm_s.pt"), ["--sampled_cutmix_lam"])
    compare(v2, rel_sampled, "v2 vs release with the sampled weight", expect_same=True)
    compare(v2, rel, "v2 vs release (clipped-box weight)", expect_same=False)

    print("soft labels (teacher), evaluation after the first epoch")
    v2 = run("v2", paths["resnet_kd"], s_kd, os.path.join(tmp, "v2_kd.pt"), ["--eval_after_epoch", "0"])
    v2_pinned = run("v2", paths["resnet_kd"], s_kd, os.path.join(tmp, "v2_kd_pin.pt"), ["--eval_after_epoch", "0", "--pin_teacher_eval"])
    rel = run("release", paths["resnet_kd"], s_kd, os.path.join(tmp, "rel_kd.pt"), ["--eval_after_epoch", "0"])
    assert any(v2["teacher_modes"][1:]), "V2 teacher should be in training mode after evaluation"
    assert not any(rel["teacher_modes"]), "teacher must stay in evaluation mode"
    compare(v2_pinned, rel, "v2 with the teacher pinned in eval mode vs release", expect_same=True)
    compare(v2, rel, "v2 with teacher mode change vs release", expect_same=False)
    print("OK")


if __name__ == "__main__":
    main()
