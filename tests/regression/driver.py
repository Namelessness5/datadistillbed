"""Run CPU training from the selected checkout and save regression data.

The output includes hyperparameters, learning rates, losses and student weights.
Optional switches control evaluation timing, teacher mode and CutMix weighting.
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ap = argparse.ArgumentParser()
ap.add_argument("--codebase", choices=["v2", "release", "nats_package"], required=True)
ap.add_argument("--allow_override", action="store_true", help="allow configuration overrides of sampled parameters")
ap.add_argument("--data_dir", required=True); ap.add_argument("--dataset", default="CIFAR10"); ap.add_argument("--cell", required=True)
ap.add_argument("--hparams_seed", type=int, required=True); ap.add_argument("--trial_seed", type=int, default=0)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--epochs", type=int, default=5); ap.add_argument("--out", required=True)
ap.add_argument("--eval_after_epoch", type=int, default=None); ap.add_argument("--pin_teacher_eval", action="store_true")
ap.add_argument("--sampled_cutmix_lam", action="store_true"); ap.add_argument("--eval_subset", type=int, default=256)
a = ap.parse_args()
sys.path.insert(0, os.getcwd())
if a.codebase in ("v2", "nats_package"):   # Load reference checkpoints on CPU.
    _torch_load = torch.load
    torch.load = lambda *args, **kw: _torch_load(*args, **{"map_location": "cpu", **kw})
from domainbed import algorithms, datasets, hparams_registry   # noqa: E402
from domainbed.lib import misc                                  # noqa: E402

cell = json.load(open(a.cell))
if a.codebase == "nats_package":   # Use the reference package's NATS settings.
    if a.hparams_seed == 0:
        hp = hparams_registry.default_hparams("ERM", a.dataset)
    else:
        hp = hparams_registry.random_hparams("ERM", a.dataset, misc.seed_hash(a.hparams_seed, a.trial_seed))
    hp.update(cell)
    if hp.get("use_NAS_model", False) and "NAS_seed" not in cell:
        hp["NAS_seed"] = misc.seed_hash(a.hparams_seed, a.trial_seed) % 15625
    hp["epochs"] = a.epochs
elif a.codebase == "v2":
    if a.hparams_seed == 0:
        hp = hparams_registry.default_hparams("ERM", a.dataset)
    else:
        hp = hparams_registry.random_hparams("ERM", a.dataset, misc.seed_hash(a.hparams_seed, a.trial_seed))
    hp.update(cell); hp["use_NAS_model"] = False
    hp["epochs"] = a.epochs
else:
    from domainbed import config
    hp, _ = config.resolve(a.dataset, a.hparams_seed, a.trial_seed, json.dumps(cell), a.epochs, allow_override=a.allow_override)
    if a.sampled_cutmix_lam:
        def cutmix_sampled(images, mode, rand_index=None, lam=None, bbox=None):
            rand_index = torch.randperm(images.size()[0]).to(images.device)
            lam = np.random.beta(1.0, 1.0)
            bbx1, bby1, bbx2, bby2 = algorithms.rand_bbox(images.size(), lam)
            images[:, :, bbx1:bbx2, bby1:bby2] = images[rand_index, :, bbx1:bbx2, bby1:bby2]
            return images, rand_index.cpu(), lam, [bbx1, bby1, bbx2, bby2]
        algorithms.cutmix = cutmix_sampled

random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
device = "cpu"
dataset = datasets.get_dataset_class(a.dataset)(a.data_dir, [1], hp)
train_set, test_set = dataset[0], dataset[1]
loader = DataLoader(train_set, batch_size=hp["batch_size"], num_workers=0, shuffle=True)
eval_loader = DataLoader(Subset(test_set, list(range(a.eval_subset))), batch_size=128, num_workers=0, shuffle=False)
algorithm = algorithms.ERM(dataset.input_shape, dataset.num_classes, 1, hp).to(device)
lrs, losses, teacher_modes = [], [], []
for epoch in range(a.epochs):
    lrs.append(float(algorithm.optimizer.param_groups[0]["lr"]))
    for x, y in loader:
        if a.pin_teacher_eval and getattr(algorithm, "tmodel", None) is not None:
            algorithm.tmodel.eval()
        tm = getattr(algorithm, "tmodel", None)
        teacher_modes.append(None if tm is None else bool(tm.training))
        losses.append(float(algorithm.update(x.float(), y.long(), None)["loss"]))
    if a.eval_after_epoch is not None and epoch == a.eval_after_epoch:
        misc.accuracy(algorithm, eval_loader, None, device)
    if epoch < a.epochs - 1:
        algorithm.update_scheduler()
state = {k: v.detach().cpu().clone() for k, v in algorithm.network.state_dict().items()}
searched = ["KD_temperature", "use_amp", "optim", "lr", "weight_decay", "scheduler", "use_warm_up", "warm_up_ratio",
            "lr_warmup_method", "batch_size", "no_bias_decay", "mix_type", "use_label_smoothing", "label_smoothing", "augment_type"]
if a.codebase == "nats_package" or hp.get("model") == "nats":   # the keys that define a NATS run in both codebases
    searched = ["NAS_seed", "use_amp", "optim", "lr", "weight_decay", "scheduler", "use_warm_up", "batch_size", "no_bias_decay", "mix_type"]
    hp_eff = {k: hp.get(k) for k in searched}
    hp_eff["label_smoothing_effective"] = float(hp.get("label_smoothing", 0.0) or 0.0) if (hp.get("use_label_smoothing") or a.codebase == "nats_package") else 0.0
    hp_eff["dsa"] = bool(hp.get("dsa_augment")) if a.codebase == "nats_package" else hp.get("augment_type") == "dsa"
    norm = [t_ for t_ in dataset[0].transform.transforms if type(t_).__name__ == "Normalize"][0]
    hp_eff["normalize_mean"] = [round(float(m), 6) for m in norm.mean]
else:
    hp_eff = {k: (hp[k].item() if hasattr(hp[k], "item") else hp[k]) for k in searched}
torch.save(dict(hparams=hp_eff, lrs=lrs, losses=losses,
                teacher_modes=teacher_modes, state=state, torch=torch.__version__, codebase=a.codebase), a.out)
print(a.codebase, "lrs", [round(l, 8) for l in lrs], "losses", [round(l, 6) for l in losses], "teacher train-mode flags", teacher_modes)
