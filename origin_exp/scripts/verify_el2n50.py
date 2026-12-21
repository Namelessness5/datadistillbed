"""Validate IPC50 membership, cache transformations, and all reference hyperparameters."""
from config_profiles import load_profile
import argparse
import csv
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torchvision.datasets import ImageFolder

from audit_actual_hparams import META, matches
from origin_jobs import BASE, CELLS, REPO, atomic_json, seed_hash
from train_el2n50 import EL2N50ImageFolder

sys.path.insert(0, str(REPO))
from domainbed import hparams_registry
from domainbed.datasets import get_transforms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    args = ap.parse_args()
    assert os.getenv('LR_SCHEME', 'old') == 'old'
    checked = 0
    for cell in CELLS:
        dataset = cell.split('-')[0].upper()
        overrides = load_profile(cell)
        for row in csv.DictReader(open(BASE / 'reference' / f'hparams_{cell.replace("-", "_")}.csv')):
            hs, ts = int(row['hparams_seed']), int(row['trial_seed'])
            hp = hparams_registry.default_hparams('ERM', dataset) if hs == 0 else hparams_registry.random_hparams('ERM', dataset, seed_hash(hs, ts))
            hp.update(overrides)
            # The reference records the scheduler-resolved value, which does
            # not exist in the raw sampler. Match algorithms.py:get_scheduler
            # at epochs=100; this changes only this preflight dictionary.
            if hp.get('use_warm_up', False):
                hp['lr_warmup_epochs'] = max(1, hp.get('warm_up_ratio', 0.0) * 100)
            # The JSONL encoder converts numpy scalar types to Python scalars.
            hp = {key: value.item() if isinstance(value, np.generic) else value
                  for key, value in hp.items()}
            for field in set(row) - META:
                assert matches(hp.get(field), row[field]), (cell, hs, ts, field, hp.get(field), row[field])
                checked += 1
    transforms_checked = 0
    for ss in range(3):
        for name in ['cifar10', 'cifar100']:
            path = args.root / 'datasets' / f's{ss}' / name
            manifest = json.loads((path / 'manifest.json').read_text())
            labels = np.load(path / 'train_targets.npy')
            indices = np.load(path / 'original_indices.npy')
            average = np.load(path / 'scores_mean.npy')
            assert len(set(indices)) == manifest['count']
            for position, sample in enumerate(manifest['samples']):
                assert indices[position] == sample['original_index'] and labels[position] == sample['label']
                assert average[indices[position]] == sample['score']
            for aug in ['none', 'dsa', 'CropFlip', 'AutoAug', 'RandAugErasing']:
                transform, _ = get_transforms((.5, .5, .5), (.2, .2, .2), 32, aug=aug)
                original = ImageFolder(str(path / 'train'), transform=transform)
                cached = EL2N50ImageFolder(str(path / 'train'), transform=transform)
                assert original.targets == cached.targets
                for index in np.linspace(0, len(cached)-1, 10, dtype=int):
                    def sample(ds):
                        random.seed(42); np.random.seed(42); torch.manual_seed(42)
                        x, y = ds[index]
                        return x, y, torch.get_rng_state(), random.getstate(), np.random.get_state()
                    a, b = sample(original), sample(cached)
                    assert torch.equal(a[0], b[0]) and a[1] == b[1]
                    assert torch.equal(a[2], b[2]) and a[3] == b[3]
                    assert a[4][0] == b[4][0] and np.array_equal(a[4][1], b[4][1]) and a[4][2:] == b[4][2:]
                    transforms_checked += 1
    result = dict(status='passed', reference_field_checks=checked, transformed_samples=transforms_checked,
                  datasets=6, selected_samples=16500)
    atomic_json(args.root / 'metadata/preflight_verification.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
