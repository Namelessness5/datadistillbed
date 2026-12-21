"""Compare closed-form learning rates with PyTorch schedulers across policies,
epoch counts and integer or fractional warm-up milestones.
"""
import itertools
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from domainbed.lib.schedule import ClosedFormLR, POLICIES, lr_factor   # noqa: E402


def v2_get_scheduler(optimizer, hparams):
    """Build the reference scheduler with an unrounded warm-up milestone."""
    after_warmup_epoch = hparams["epochs"] - hparams.get("lr_warmup_epochs", 0.0)
    if hparams.get('use_warm_up', False):
        hparams['lr_warmup_epochs'] = max(1, hparams.get('warm_up_ratio', 0.0) * hparams["epochs"])
    if hparams["scheduler"] == "steplr":
        main_lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=(after_warmup_epoch // 3), gamma=0.1)
    elif hparams["scheduler"] == "cosineannealinglr":
        main_lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=after_warmup_epoch, eta_min=0.0)
    elif hparams["scheduler"] == "ncfm_steplr":
        main_lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[after_warmup_epoch // 5, 2 * after_warmup_epoch // 5, 3 * after_warmup_epoch // 5,
                                   4 * after_warmup_epoch // 5], gamma=0.5)
    elif hparams["scheduler"] == "dm_steplr":
        main_lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[after_warmup_epoch // 2], gamma=0.1)
    elif hparams["scheduler"] == "exponentiallr":
        main_lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.98)
    elif hparams["scheduler"] == "polynomiallr":
        main_lr_scheduler = torch.optim.lr_scheduler.PolynomialLR(optimizer, total_iters=after_warmup_epoch, power=0.9)
    elif hparams["scheduler"] == "linearlr":
        main_lr_scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, total_iters=after_warmup_epoch, start_factor=1.0, end_factor=0.0)
    elif hparams["scheduler"] == "constant":
        main_lr_scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=int(after_warmup_epoch) + 10)
    else:
        raise RuntimeError(hparams["scheduler"])
    if hparams.get("lr_warmup_epochs", 0) > 0:
        if hparams["lr_warmup_method"] == "linear":
            warmup_lr_scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, total_iters=hparams.get("lr_warmup_epochs", 0))
        elif hparams["lr_warmup_method"] == "constant":
            warmup_lr_scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=0.01, total_iters=hparams.get("lr_warmup_epochs", 0))
        else:
            raise RuntimeError(hparams["lr_warmup_method"])
        lr_scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup_lr_scheduler, main_lr_scheduler],
                                                             milestones=[hparams.get("lr_warmup_epochs", 0)])
    else:
        lr_scheduler = main_lr_scheduler
    return lr_scheduler


def v2_lrs(hparams, epochs, base_lr=0.1):
    """Record the reference learning rate at the start of each epoch."""
    import warnings
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=base_lr)
    hp = dict(hparams, epochs=epochs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sch = v2_get_scheduler(opt, hp)
        lrs = []
        for e in range(epochs):
            lrs.append(opt.param_groups[0]["lr"])
            if e < epochs - 1:
                sch.step()
    return np.array(lrs), hp


def closed_form_lrs(hparams, epochs, base_lr=0.1):
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=base_lr)
    sch = ClosedFormLR(opt, hparams, epochs)
    lrs = []
    for e in range(epochs):
        lrs.append(opt.param_groups[0]["lr"])
        if e < epochs - 1:
            sch.step()
    assert np.allclose(lrs, base_lr * np.array(sch.factors()))
    return np.array(lrs)


def cases():
    lengths = [5, 10, 50, 100, 350]
    ratios = {"one-epoch": 0.002, "fractional": 0.0583, "default": 0.05, "tenth": 0.1, "fifth": 0.2}
    for policy in POLICIES:
        for L in lengths:
            yield dict(scheduler=policy, use_warm_up=False, warm_up_ratio=0.05, lr_warmup_method="linear"), L, "no warm-up"
            for method in ("linear", "constant"):
                for name, ratio in ratios.items():
                    yield dict(scheduler=policy, use_warm_up=True, warm_up_ratio=ratio, lr_warmup_method=method), L, name


def extra_step_factor(policy, H):
    """Account for the extra step at a fractional milestone in PyTorch 2.6+."""
    if policy == "exponentiallr":
        return 0.98
    if policy == "polynomiallr":
        return (1.0 / (1.0 + 1.0 / H)) ** 0.9
    if policy == "cosineannealinglr":
        return 2.0 / (1.0 + math.cos(math.pi / H))
    return 1.0


TORCH_NEW = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 6)


def main():
    n = 0; worst = 0.0; failures = []; characterized = 0
    for hp, L, name in cases():
        ref, stored = v2_lrs(hp, L)
        got = closed_form_lrs(hp, L)
        # Replay a stored configuration without derived fields.
        replay = {k: v for k, v in stored.items() if k != "lr_warmup_epochs" and k != "epochs"}
        got2 = closed_form_lrs(replay, L)
        assert np.max(np.abs(got - got2)) == 0.0, "replaying a stored dictionary must give the same schedule"
        m = stored.get("lr_warmup_epochs")
        fractional = hp["use_warm_up"] and m is not None and not float(m).is_integer()
        expected = got.copy()
        if TORCH_NEW and fractional:
            k0 = math.ceil(m)
            expected[k0:] = got[k0:] * extra_step_factor(hp["scheduler"], L)
            characterized += expected is not got and extra_step_factor(hp["scheduler"], L) != 1.0
        err = np.max(np.abs(ref - expected) / np.maximum(np.abs(ref), 1e-12))
        worst = max(worst, err); n += 1
        if err > 1e-9:
            failures.append((hp["scheduler"], hp["lr_warmup_method"] if hp["use_warm_up"] else "-", name, L, err, ref[:6], got[:6]))
    print(f"torch {torch.__version__}: {n} cases, worst relative deviation {worst:.2e}"
          + (f"; {characterized} fractional-milestone cases carry the documented extra chainable step of PyTorch >= 2.6" if TORCH_NEW else " (exact match expected)"))
    for f in failures:
        print("MISMATCH", f)
    # Check fractional and integer milestones explicitly.
    hp = dict(scheduler="cosineannealinglr", use_warm_up=True, warm_up_ratio=0.0583, lr_warmup_method="constant")
    assert abs(lr_factor(100, 300, hp) / lr_factor(0, 300, hp) - (1 + math.cos(math.pi * (100 - 18) / 300)) / 2) < 1e-12
    assert all(lr_factor(e, 300, hp) <= 0.01 + 1e-12 for e in range(300)), "constant warm-up with a fractional milestone keeps 0.01"
    hp = dict(scheduler="cosineannealinglr", use_warm_up=True, warm_up_ratio=0.05, lr_warmup_method="linear")
    assert lr_factor(15, 300, hp) == 1.0 and lr_factor(14, 300, hp) < 1.0, "an integral milestone restarts from the base rate"
    assert not failures, f"{len(failures)} mismatching cases"
    print("OK")


if __name__ == "__main__":
    main()
