from config_profiles import write_profile
"""Manifest and Slurm worker for three fixed Random-50 subsets."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from origin_jobs import BASE, REPO, CELLS, atomic_json, records, seed_hash


def manifest(root, epochs=100):
    sets = {(r['dataset'], r['subset_seed']): r for r in json.loads((root / 'metadata/datasets.json').read_text())}
    runs = []
    for cell in CELLS:
        refs = {(int(r['hparams_seed']), int(r['trial_seed'])): r for r in
                csv.DictReader(open(BASE / 'reference' / f'hparams_{cell.replace("-", "_")}.csv'))}
        for ss in range(3):
            for hs in range(100):
                for ts in range(3):
                    ref = refs.get((hs, ts), {})
                    # Estimate resources from the same CIFAR-10 seed pair when needed.
                    if not ref:
                        assert (cell, hs, ts) == ('cifar100', 48, 0)
                        ref = next(r for r in csv.DictReader(open(BASE / 'reference/hparams_cifar10.csv'))
                                   if (int(r['hparams_seed']), int(r['trial_seed'])) == (hs, ts))
                    dataset = cell.split('-')[0]
                    runs.append(dict(cell=cell, dataset=dataset.upper(), subset_seed=ss,
                                     subset_sha256=sets[(dataset, ss)]['manifest_sha256'],
                                     hparams_seed=hs, trial_seed=ts, seed=seed_hash(dataset.upper(), 'ERM', [1], hs, ts),
                                     key=f'h{hs:03d}_t{ts}', batch_size=int(ref['batch_size']),
                                     use_amp=ref['use_amp'], augment_type=ref['augment_type'], epochs=epochs))
    assert len(runs) == len({(r['cell'], r['subset_seed'], r['key']) for r in runs}) == 3600
    atomic_json(root / 'metadata/manifest.json', runs)
    return runs


def output_path(root, run, pilot=False):
    return root / ('pilot' if pilot else 'results') / f"s{run['subset_seed']}" / ('origin-dmb-' + run['cell']) / run['key']


def result_state(out, epochs=100):
    recs = records(out)
    if not recs:
        return 'missing_records'
    last = recs[-1]
    if math.isnan(last.get('loss', 0)):
        return 'nan'
    size = {'CIFAR10': 500, 'CIFAR100': 5000}.get(last.get('args', {}).get('dataset'))
    batch = last.get('hparams', {}).get('batch_size')
    expected_steps = epochs * math.ceil(size / batch) if size and batch else None
    if (last.get('epoch', 0) >= epochs and last.get('args', {}).get('epochs') == epochs
            and last.get('step') == expected_steps
            and math.isfinite(last.get('loss', float('nan')))
            and math.isfinite(last.get('env1_in_acc', float('nan')))):
        return 'complete'
    return 'incomplete'


def command(run, out, data):
    if 'pt' in str(data):
        alias = Path('/tmp') / ('random50_data_' + os.environ['SLURM_JOB_ID'])
        if alias.exists():
            assert alias.resolve() == data.resolve()
        else:
            alias.symlink_to(data, target_is_directory=True)
        data = alias
    dataset = run['cell'].split('-')[0]
    cfg = 'origin_' + run['cell'].replace('-', '_') + '.json'
    return [sys.executable, str(BASE / 'scripts/train_random50.py'),
            '--dataset', run['dataset'], '--algorithm', 'ERM', '--test_envs', '1',
            '--holdout_fraction', '0.2', '--hparams_seed', str(run['hparams_seed']),
            '--trial_seed', str(run['trial_seed']), '--seed', str(run['seed']),
            '--data_dir', str(data / f"s{run['subset_seed']}" / dataset / 'train'),
            '--task', 'domain_generalization', '--train_test', 'True',
            '--checkpoint_freq', '50', '--epochs', str(run.get('epochs', 100)), '--n_steps', '5000000000',
            '--hparams', str(write_profile(cfg, out / 'hparams.json')), '--output_dir', str(out)]


def execute(runs, root, data, pilot=False, label='batch'):
    active, finished = [], []
    try:
        for run in runs:
            out = output_path(root, run, pilot)
            existing = result_state(out, run.get('epochs', 100))
            if not pilot and existing in ('complete', 'nan') and (out / 'execution.json').exists():
                finished.append(json.loads((out / 'execution.json').read_text()))
                continue
            if out.exists():
                archive = root / 'attempts' / label / f"s{run['subset_seed']}" / ('origin-dmb-' + run['cell'])
                archive.mkdir(parents=True, exist_ok=True)
                out.rename(archive / (run['key'] + '_' + str(time.time_ns())))
            out.mkdir(parents=True)
            cmd = command(run, out, data)
            atomic_json(out / 'launch.json', dict(command=cmd, run=run, slurm_job=os.getenv('SLURM_JOB_ID'),
                        node=os.uname().nodename, time=time.time(), pilot=pilot,
                        gpu=os.getenv('RANDOM50_GPU_NAME'), partition=os.getenv('SLURM_JOB_PARTITION')))
            log = (out / 'process.log').open('w')
            proc = subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            active.append(dict(proc=proc, log=log, run=run, out=out, start=time.monotonic(), observations=[]))
        while active:
            for item in active[:]:
                proc, out = item['proc'], item['out']
                recs = records(out)
                if recs and (not item['observations'] or recs[-1]['step'] != item['observations'][-1]['step']):
                    item['observations'].append(dict(epoch=recs[-1]['epoch'], step=recs[-1]['step'],
                                                     elapsed=time.monotonic() - item['start']))
                profiled = pilot and len(recs) >= 5
                timed_out = pilot and time.monotonic() - item['start'] > 1200
                if proc.poll() is None and (profiled or timed_out):
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=30)
                if proc.poll() is None:
                    continue
                item['log'].close()
                state = result_state(out, item['run'].get('epochs', 100))
                if pilot and profiled:
                    state = 'profiled'
                elif pilot and timed_out:
                    state = 'pilot_timeout'
                elif proc.returncode != 0:
                    state = 'runtime_error'
                last = recs[-1] if recs else {}
                result = dict(item['run'], state=state, returncode=proc.returncode,
                              elapsed_seconds=time.monotonic() - item['start'],
                              epoch=last.get('epoch'), mem_gb=last.get('mem_gb'), acc=last.get('env1_in_acc'),
                              observations=item['observations'])
                atomic_json(out / 'execution.json', result)
                print(json.dumps(result), flush=True)
                finished.append(result)
                active.remove(item)
            if active:
                time.sleep(2)
    finally:
        for item in active:
            if item['proc'].poll() is None:
                os.killpg(item['proc'].pid, signal.SIGTERM)
            item['log'].close()
    return finished


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['manifest', 'pilot', 'worker'])
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--data', type=Path)
    ap.add_argument('--index', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=100, help='Training horizon stored in the manifest')
    args = ap.parse_args()
    root = args.root
    if args.mode == 'manifest':
        assert args.epochs >= 50
        print('Created', len(manifest(root, args.epochs)), 'runs')
        return
    runs = json.loads((root / 'metadata/manifest.json').read_text())
    if args.mode == 'pilot':
        selected = []
        for cell in CELLS:
            selected.append(next(r for r in runs if r['cell'] == cell and r['subset_seed'] == 0 and r['hparams_seed'] == 0 and r['trial_seed'] == 1))
            candidates = [r for r in runs if r['cell'] == cell and r['subset_seed'] == 0 and r['augment_type'] == 'RandAugErasing']
            selected.append(min(candidates, key=lambda r: abs(r['batch_size'] - 512)))
        results = execute(selected, root, args.data, pilot=True)
        atomic_json(root / 'metadata/pilot_summary.json', results)
        if any(r['state'] != 'profiled' for r in results):
            sys.exit(1)
        return
    batches = json.loads((root / 'metadata/batches.json').read_text())
    selected = [runs[i] for i in batches[args.index]]
    results = execute(selected, root, args.data, label=f'batch{args.index}')
    for result in list(results):
        if result['state'] not in ('complete', 'nan'):
            run = next(r for r in selected if (r['cell'], r['subset_seed'], r['key']) ==
                       (result['cell'], result['subset_seed'], result['key']))
            retry = execute([run], root, args.data, label=f'retry{args.index}')[0]
            results[results.index(result)] = retry
    atomic_json(root / f'metadata/batch_{args.index}.json', results)
    if any(r['state'] not in ('complete', 'nan') for r in results):
        sys.exit(1)


if __name__ == '__main__':
    main()
