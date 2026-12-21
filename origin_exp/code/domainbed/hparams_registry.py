# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
import os
import numpy as np
from domainbed.lib import misc

# Optimizer-specific learning rates for LR_SCHEME=new.
# LR_SCHEME=new: lr = LR_BASES[optim] * 10**lr_log_multiplier, multiplier ~ U(-1.5, 1.5)
# LR_SCHEME=old (default): lr ~ 5 * 10^U(-5, -1), independent of optimizer
LR_SCHEME = os.environ.get("LR_SCHEME", "old")
LR_BASES = {
    'adam':  3e-3,
    'adamw': 5e-3,
    'nadam': 3e-3,
    'sgd':   5e-2,
    'asgd':  5e-2,
}

def _define_hparam(hparams, hparam_name, default_val, random_val_fn):
    hparams[hparam_name] = (hparams, hparam_name, default_val, random_val_fn)


def _hparams(algorithm, dataset, random_seed):
    """
    Global registry of hyperparams. Each entry is a (default, random) tuple.
    New algorithms / networks / etc. should add entries here.
    """
    SMALL_IMAGES = ['Debug28', 'RotatedMNIST', 'ColoredMNIST', 'CIFAR10', 'CIFAR100']

    hparams = {}

    def _hparam(name, default_val, random_val_fn):
        """Define a hyperparameter. random_val_fn takes a RandomState and
        returns a random hyperparameter value."""
        assert(name not in hparams)
        random_state = np.random.RandomState(
            misc.seed_hash(random_seed, name)
        )
        hparams[name] = (default_val, random_val_fn(random_state))

    # Unconditional hparam definitions.

    _hparam('class_balanced', False, lambda r: False)
    # TODO: nonlinear classifiers disabled
    _hparam('nonlinear_classifier', False,
            lambda r: bool(r.choice([False, False])))


    # Dataset-and-algorithm-specific hparam definitions. Each block of code
    # below corresponds to exactly one hparam. Avoid nested conditionals.

    _hparam('knowledge_distillation', True, lambda r: r.choice([True, False]))
    _hparam('KD_temperature', 5, lambda r: r.choice(list(range(1, 21))))
    _hparam('use_amp', False, lambda r: r.choice([True, False]))

    # Optimizer must be defined before lr in the new scheme so we can compute lr from optim+multiplier
    _hparam('optim', 'adamw', lambda r: r.choice(['adam', 'sgd', 'asgd', 'adamw', 'nadam']))

    if LR_SCHEME == "new":
        # Record lr_scheme and the sampled multiplier for analysis
        hparams['lr_scheme'] = ("new", "new")
        _hparam('lr_log_multiplier', 0.0, lambda r: r.uniform(-1.5, 1.5))
        _optim_val = hparams['optim'][1]
        _lr_mult   = hparams['lr_log_multiplier'][1]
        _lr_base   = LR_BASES.get(_optim_val, 5e-3)
        _lr_val    = float(_lr_base * 10 ** _lr_mult)
        hparams['lr'] = (_lr_base, _lr_val)
    else:
        hparams['lr_scheme'] = ("old", "old")
        hparams['lr_log_multiplier'] = (0.0, 0.0)
        _hparam('lr', 5e-3, lambda r: 5 * 10**r.uniform(-5.0, -1.0))

    _hparam('use_weight_decay', True, lambda r: r.choice([True, False]))
    if hparams['use_weight_decay']:
        _hparam('weight_decay', 1e-4, lambda r: 10**r.uniform(-6.0, -2.0))
    else:
        hparams['weight_decay'] = (0, 0)

    _hparam('scheduler', 'cosineannealinglr', lambda r: r.choice(['steplr', 'cosineannealinglr', 'polynomiallr', 'linearlr', 'constant']))
    _hparam('use_warm_up', True, lambda r: r.choice([True, False]))
    _hparam('warm_up_ratio', 0.05, lambda r: r.uniform(0.01, 0.2))
    _hparam("lr_warmup_method", "linear", lambda r: r.choice(["linear", "constant"]))
    _hparam('batch_size', 256, lambda r: int(2**r.uniform(7, 11)))

    _hparam('no_bias_decay', True, lambda r: r.choice([True, False]))

    # Model selection
    _hparam('model', 'convnet', lambda r: r.choice(['convnet']))
    _hparam('use_NAS_model', False, lambda r: False)  # NAS not supported for CIFAR
    hparams['NAS_seed'] = (random_seed, random_seed)

    # augmentation
    _hparam('mix_type', None, lambda r: r.choice(['mixup', "cutmix", "mixup_or_cutmix", None]))
    _hparam('use_label_smoothing', True, lambda r: r.choice([True, False]))
    _hparam('label_smoothing', 0.2, lambda r: r.uniform(0.1, 0.5))

    _hparam('augment_type', "none", lambda r: r.choice(["none", "dsa", "CropFlip", "AutoAug", "RandAugErasing"]))

    return hparams

def default_hparams(algorithm, dataset):
    return {a: b for a, (b, c) in _hparams(algorithm, dataset, 0).items()}


def random_hparams(algorithm, dataset, seed):
    return {a: c for a, (b, c) in _hparams(algorithm, dataset, seed).items()}
