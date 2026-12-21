"""Compute learning rates by zero-based epoch.

Decay starts at ceil(m) and uses the full epoch count as its horizon. At an
integer warm-up milestone m, decay starts from the base rate. For fractional m,
it starts from the warm-up rate at floor(m).
"""
import math

WARMUP_START = 0.01
POLICIES = ("steplr", "cosineannealinglr", "ncfm_steplr", "dm_steplr", "exponentiallr", "polynomiallr",
            "linearlr", "constant")


def warmup_milestone(hparams, epochs):
    """Return the unrounded warm-up milestone, or None if warm-up is disabled."""
    if not hparams.get("use_warm_up", False):
        return None
    return max(1, hparams["warm_up_ratio"] * epochs)


def decay_factor(policy, k, horizon):
    """Return the decay multiplier after k scheduler steps over the given horizon."""
    H = horizon
    if policy == "steplr":
        return 0.1 ** (k // max(1, H // 3))
    if policy == "cosineannealinglr":
        return (1 + math.cos(math.pi * k / H)) / 2
    if policy == "ncfm_steplr":
        milestones = [H // 5, 2 * H // 5, 3 * H // 5, 4 * H // 5]
        return 0.5 ** sum(1 for ms in milestones if k >= ms)
    if policy == "dm_steplr":
        return 0.1 ** (1 if k >= H // 2 else 0)
    if policy == "exponentiallr":
        return 0.98 ** k
    if policy == "polynomiallr":
        return (1.0 - min(k, H) / H) ** 0.9
    if policy == "linearlr":
        return 1.0 - min(k, H) / H
    if policy == "constant":
        return 1.0
    raise RuntimeError(f"Invalid lr scheduler '{policy}'. Supported: {', '.join(POLICIES)}")


def warmup_factor(epoch, m, method):
    if method == "constant":
        return WARMUP_START
    if method == "linear":
        return WARMUP_START + (1 - WARMUP_START) * epoch / m
    raise RuntimeError(f"Invalid warmup lr method '{method}'. Only linear and constant are supported.")


def lr_factor(epoch, epochs, hparams):
    """Factor applied to the base learning rate in epoch `epoch` (0-based) of a run of `epochs` epochs."""
    policy = hparams["scheduler"]
    H = epochs
    m = warmup_milestone(hparams, epochs)
    if m is None:
        return decay_factor(policy, epoch, H)
    if epoch < m:
        return warmup_factor(epoch, m, hparams["lr_warmup_method"])
    k = epoch - math.ceil(m)
    if float(m).is_integer():
        return decay_factor(policy, k, H)           # the milestone fires: decay from the base rate
    peak = warmup_factor(math.floor(m), m, hparams["lr_warmup_method"])   # the last warm-up value persists
    return peak * decay_factor(policy, k, H)


def describe(epochs, hparams):
    """One line for the run log: what the schedule does."""
    m = warmup_milestone(hparams, epochs)
    s = f"lr schedule: {hparams['scheduler']} over {epochs} epochs"
    if m is None:
        return s + ", no warm-up"
    kind = "fires at epoch %d (decay restarts from the base rate)" % m if float(m).is_integer() else \
        "never fires (the warm-up value reached at epoch %d persists into the decay)" % math.floor(m)
    return s + f", {hparams['lr_warmup_method']} warm-up with milestone {m:g}: {kind}"


class ClosedFormLR:
    """Per-epoch scheduler: after construction the optimizer holds the epoch-0 rate; step() moves to the next epoch."""

    def __init__(self, optimizer, hparams, epochs):
        self.optimizer, self.hparams, self.epochs = optimizer, hparams, int(epochs)
        self.base_lrs = [group.setdefault("initial_lr", group["lr"]) for group in optimizer.param_groups]
        self.last_epoch = 0
        self._apply()

    def _apply(self):
        f = lr_factor(self.last_epoch, self.epochs, self.hparams)
        for group, base in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base * f

    def step(self):
        self.last_epoch += 1
        self._apply()

    def get_last_lr(self):
        return [group["lr"] for group in self.optimizer.param_groups]

    def factors(self):
        return [lr_factor(e, self.epochs, self.hparams) for e in range(self.epochs)]
