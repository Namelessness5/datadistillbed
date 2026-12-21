"""Compare CPU training against a NATS checkout with matching topology and augmentation.

Set DD_NATS_CHECKOUT to the reference package and DD_DATA_ROOT to the CIFAR data.
Check hyperparameters, learning rates, losses and final weights.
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
sys.path.insert(0, RELEASE)
PKG = os.environ.get("DD_NATS_CHECKOUT")
DATA_ROOT = os.environ.get("DD_DATA_ROOT")


def make_folder(root, dataset, per_class):
    import torchvision
    from PIL import Image
    if os.path.isdir(root):
        return root
    ds = getattr(torchvision.datasets, dataset)(os.path.join(DATA_ROOT, dataset.lower()), train=True, download=False)
    t = np.array(ds.targets)
    for c in range(len(ds.classes)):
        d = os.path.join(root, f"new{c:03d}"); os.makedirs(d, exist_ok=True)
        for i in np.where(t == c)[0][:per_class]:
            Image.fromarray(ds.data[i]).save(os.path.join(d, f"img{i:05d}.png"))
    return root


def run(codebase, cell, data, dataset, hseed, tseed, out):
    cwd = PKG if codebase == "nats_package" else RELEASE
    cmd = [sys.executable, os.path.join(HERE, "regression", "driver.py"), "--codebase", codebase, "--data_dir", data, "--dataset", dataset,
           "--cell", cell, "--hparams_seed", str(hseed), "--trial_seed", str(tseed), "--seed", "11", "--epochs", "5", "--out", out]
    if codebase == "release":
        cmd.append("--allow_override")
    env = dict(os.environ, DD_DATA_ROOT=DATA_ROOT, OMP_NUM_THREADS="8", PYTHONPATH=cwd, NATS_BENCH_PATH=os.path.join(PKG, "nats_bench_subset.json"))
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{codebase} driver failed:\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}")
    return torch.load(out, weights_only=False)


def main():
    missing = [n for n, v in (("DD_NATS_CHECKOUT", PKG), ("DD_DATA_ROOT", DATA_ROOT)) if not v]
    if missing:
        raise SystemExit("set " + ", ".join(missing))
    tmp = tempfile.mkdtemp(prefix="dd_nats_regression_")
    data = {"CIFAR10": make_folder(os.path.join(tmp, "cifar10_60pc"), "CIFAR10", 60), "CIFAR100": make_folder(os.path.join(tmp, "cifar100_3pc"), "CIFAR100", 3)}
    pkg_cell = json.load(open(os.path.join(PKG, "tools", "configs", "exp_july_nas_cifar10.json")))
    worst = 0.0
    for dataset in ("CIFAR10", "CIFAR100"):
        pc = dict(pkg_cell, dataset=dataset.lower()); pcp = os.path.join(tmp, f"pkg_{dataset}.json"); json.dump(pc, open(pcp, "w"))
        from domainbed.lib import misc
        for hseed, tseed in ((0, 0), (0, 2), (7, 1), (42, 0)):
            # Compare the same topology and switches even at the fixed package's default seed.
            with open(os.path.join(RELEASE, "tools", "configs", "nats", "example.json")) as f:
                aligned = json.load(f)
            aligned.update(NAS_seed=misc.seed_hash(hseed, tseed) % 15625,
                           augment_type="PadCropFlip", mix_type=None)
            rc = os.path.join(tmp, f"release_{dataset}_{hseed}_{tseed}.json")
            with open(rc, "w") as f:
                json.dump(aligned, f)
            p = run("nats_package", pcp, data[dataset], dataset, hseed, tseed, os.path.join(tmp, f"p_{dataset}_{hseed}_{tseed}.pt"))
            r = run("release", rc, data[dataset], dataset, hseed, tseed, os.path.join(tmp, f"r_{dataset}_{hseed}_{tseed}.pt"))
            assert p["hparams"] == r["hparams"], f"{dataset} ({hseed}, {tseed}): the recipes differ\\n package {p['hparams']}\\n release {r['hparams']}"
            assert np.allclose(p["lrs"], r["lrs"], rtol=1e-9), (p["lrs"], r["lrs"])
            assert np.allclose(p["losses"], r["losses"], rtol=1e-5, atol=1e-6), (p["losses"][:4], r["losses"][:4])
            keys = set(p["state"]) & set(r["state"]); assert keys and len(keys) == len(p["state"]) == len(r["state"])
            dmax = max(float((p["state"][k].float() - r["state"][k].float()).abs().max()) for k in keys)
            worst = max(worst, dmax)
            assert dmax < 1e-4, f"{dataset} ({hseed}, {tseed}): final weights differ by {dmax}"
            print(f"  ok: {dataset} key ({hseed}, {tseed}), topology {r['hparams']['NAS_seed']}: same recipe, lrs and losses "
                  f"({len(r['losses'])} steps), weights within {dmax:.1e}")
    print(f"largest weight difference {worst:.1e}")
    print("OK")


if __name__ == "__main__":
    main()
