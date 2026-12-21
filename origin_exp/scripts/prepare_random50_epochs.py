from config_profiles import load_profile
"""Freeze a fresh epoch experiment, reusing the existing six random subsets."""
import argparse
import csv
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys

import numpy as np

from audit_actual_hparams import META, matches
from collect_random50 import expected_reference_value
from origin_jobs import BASE, REPO, CELLS, atomic_json, seed_hash, records
from random50_jobs import manifest, command, result_state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--previous', type=Path, default=Path('./outputs/random50'))
    ap.add_argument('--epochs', type=int, default=300)
    args = ap.parse_args()
    root, previous, epochs = args.root, args.previous, args.epochs
    assert not root.exists(), 'Use a new output root'
    assert epochs == 300
    assert os.getenv('LR_SCHEME', 'old') == 'old'
    root.mkdir()
    for name in ['metadata', 'logs', 'validation']:
        (root/name).mkdir()
    (root/'datasets').symlink_to(previous/'datasets', target_is_directory=True)
    shutil.copy2(previous/'metadata/datasets.json', root/'metadata/datasets.json')
    datasets = json.loads((root/'metadata/datasets.json').read_text())
    subset_hashes = {}
    for d in datasets:
        base = root/d['relative_path']
        assert hashlib.sha256((base/'manifest.json').read_bytes()).hexdigest() == d['manifest_sha256']
        indices = np.load(base/'original_indices.npy')
        labels = np.load(base/'train_targets.npy')
        pixels = np.load(base/'train_imagefolder.npy', mmap_mode='r')
        nc = 10 if d['dataset'] == 'cifar10' else 100
        assert len(indices) == len(set(indices)) == len(labels) == 50*nc
        assert np.all(np.bincount(labels, minlength=nc) == 50)
        assert pixels.shape == (50*nc, 32, 32, 3) and pixels.dtype == np.uint8
        for filename in ['manifest.json', 'original_indices.npy', 'train_targets.npy', 'train_imagefolder.npy']:
            subset_hashes[str((base/filename).relative_to(root))] = hashlib.sha256((base/filename).read_bytes()).hexdigest()
    runs = manifest(root, epochs)
    old_runs = json.loads((previous/'metadata/manifest.json').read_text())
    assert [{k:v for k,v in r.items() if k != 'epochs'} for r in runs] == old_runs
    for run in runs:
        cmd = command(run, root/'validation/command_only', Path('/tmp/random_data'))
        assert cmd[cmd.index('--epochs')+1] == str(epochs)
        assert cmd[cmd.index('--seed')+1] == str(run['seed'])
    sys.path.insert(0, str(REPO))
    from domainbed import hparams_registry
    checked, adjusted, expected = 0, 0, []
    for cell in CELLS:
        refs = {(int(r['hparams_seed']), int(r['trial_seed'])):r for r in csv.DictReader(open(BASE/'reference'/f'hparams_{cell.replace("-", "_")}.csv'))}
        override = load_profile(cell)
        for hs in range(100):
            for ts in range(3):
                dataset = cell.split('-')[0].upper()
                hp = hparams_registry.default_hparams('ERM', dataset) if hs == 0 else hparams_registry.random_hparams('ERM', dataset, seed_hash(hs, ts))
                hp.update(override)
                if hp.get('use_warm_up', False):
                    hp['lr_warmup_epochs'] = max(1, hp.get('warm_up_ratio', 0.)*epochs)
                    adjusted += 1
                hp = {k:v.item() if isinstance(v, np.generic) else v for k,v in hp.items()}
                hp['epochs'] = epochs
                if (hs, ts) in refs:
                    ref = refs[(hs, ts)]
                    for field in set(ref)-META:
                        assert matches(hp.get(field), expected_reference_value(field, ref, epochs)), (cell, hs, ts, field)
                        checked += 1
                expected.append(dict(cell=cell, hparams_seed=hs, trial_seed=ts, hparams=hp))
    atomic_json(root/'metadata/expected_hparams.json', expected)
    # Reject incomplete runs or outputs from a different training horizon.
    old_out = previous/'results/s0/origin-dmb-cifar10/h000_t1'
    assert result_state(old_out, 100) == 'complete'
    assert result_state(old_out, epochs) == 'incomplete'
    fake = json.loads(json.dumps(records(old_out)[-1]))
    fixture = root/'validation/synthetic_completion_do_not_report'
    fixture.mkdir()
    fake['args']['epochs'] = epochs
    fake['hparams']['epochs'] = epochs
    fake['epoch'] = epochs
    fake['step'] = epochs*math.ceil(500/fake['hparams']['batch_size'])
    (fixture/'results.jsonl').write_text(json.dumps(fake)+'\n')
    assert result_state(fixture, epochs) == 'complete'
    fake['step'] -= 1
    (fixture/'results.jsonl').write_text(json.dumps(fake)+'\n')
    assert result_state(fixture, epochs) == 'incomplete'
    core = {}
    for p in (REPO/'domainbed').rglob('*.py'):
        relative = p.relative_to(BASE)
        assert p.read_bytes() == (previous/'source'/relative).read_bytes(), relative
        core[str(relative)] = hashlib.sha256(p.read_bytes()).hexdigest()
    atomic_json(root/'metadata/training_core_sha256.json', core)
    atomic_json(root/'metadata/dataset_reuse.json', dict(previous=str(previous), subset_files_sha256=subset_hashes,
                original_manifest_identical=True, sampling_performed=False, images=16500,
                storage='read-only use of existing datasets via symlink'))
    atomic_json(root/'metadata/epoch_comparison.json', dict(previous=str(previous), old_epochs=100, epochs=epochs,
                same_subsets=True, same_sampled_hparams=True, start='from scratch with original seeds',
                scheduler='existing implementation with epochs=300 and original warm_up_ratio',
                checkpoint_freq=50, old_checkpoints='weights were not saved'))
    atomic_json(root/'metadata/preflight_verification.json', dict(status='passed', epochs=epochs, runs=len(runs),
                reference_field_checks=checked, warmup_adjusted_configurations=adjusted, datasets=6,
                images=16500, identical_training_core_files=len(core), completion_checks=4,
                timestamp=datetime.datetime.now().astimezone().isoformat()))
    source = root/'source'
    for folder in ['code', 'scripts', 'reference']:
        shutil.copytree(BASE/folder, source/folder, ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    atomic_json(root/'metadata/source_sha256.json', {str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest()
                for p in source.rglob('*') if p.is_file()})
    print((root/'metadata/preflight_verification.json').read_text())


if __name__ == '__main__':
    main()
