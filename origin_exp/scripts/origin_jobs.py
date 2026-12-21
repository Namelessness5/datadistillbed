from config_profiles import write_profile
"""Slurm-friendly origin manifest, worker, pilot, and result audit."""
import argparse
import collections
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

BASE = Path(__file__).resolve().parents[1]
REPO = BASE / 'code'
CELLS = ['cifar10', 'cifar100', 'cifar10-resnet', 'cifar100-resnet']


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def seed_hash(*args):
    return int(hashlib.md5(str(args).encode()).hexdigest(), 16) % (2**31)


def manifest(root):
    runs = []
    for cell in CELLS:
        refs = {(int(r['hparams_seed']), int(r['trial_seed'])): r for r in
                csv.DictReader(open(BASE / 'reference' / f'hparams_{cell.replace("-", "_")}.csv'))}
        dataset = cell.split('-')[0].upper()
        # Generate the entire seed grid even if the CSV has missing rows.
        for hs in range(100):
            for ts in range(3):
                ref = refs.get((hs, ts), {})
                runs.append(dict(cell=cell, dataset=dataset, hparams_seed=hs,
                                 trial_seed=ts, seed=seed_hash(dataset, 'ERM', [1], hs, ts),
                                 ref_complete=ref.get('complete'), ref_hash=ref.get('run_hash'),
                                 batch_size=int(ref.get('batch_size', 256)),
                                 use_amp=ref.get('use_amp'), augment_type=ref.get('augment_type'),
                                 key=f'h{hs:03d}_t{ts}'))
    atomic_json(root / 'metadata/manifest.json', runs)
    return runs


def records(out):
    path = out / 'results.jsonl'
    if not path.exists():
        return []
    result = []
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if result and row.get('epoch', 0) < result[-1].get('epoch', 0):
            result = []
        result.append(row)
    return result


def complete(out):
    rows = records(out)
    return bool(rows and rows[-1].get('epoch', 0) >= 98.5 and
                math.isfinite(rows[-1].get('env1_in_acc', float('nan'))))


def command(run, out, data):
    # Use a numeric path alias to avoid matching the tensor loader's 'pt' check.
    if 'pt' in str(data):
        alias = Path('/tmp') / ('origin_data_' + os.environ['SLURM_JOB_ID'])
        if alias.exists():
            assert alias.resolve() == data.resolve(), (alias, data)
        else:
            alias.symlink_to(data, target_is_directory=True)
        data = alias
    cfg = 'origin_' + run['cell'].replace('-', '_') + '.json'
    return [sys.executable, str(BASE / 'scripts/train_origin.py'),
            '--dataset', run['dataset'], '--algorithm', 'ERM', '--test_envs', '1',
            '--holdout_fraction', '0.2', '--hparams_seed', str(run['hparams_seed']),
            '--trial_seed', str(run['trial_seed']), '--seed', str(run['seed']),
            '--data_dir', str(data / run['cell'].split('-')[0] / 'train'),
            '--task', 'domain_generalization', '--train_test', 'True',
            '--checkpoint_freq', '50', '--epochs', '100', '--n_steps', '5000000000',
            '--hparams', str(write_profile(cfg, out / 'hparams.json')), '--output_dir', str(out)]


def execute(runs, root, data, pilot=False, label='batch'):
    active, results = [], []
    for run in runs:
        base = root / 'pilot' / label if pilot else root / 'results'
        out = base / ('origin-dmb-' + run['cell']) / run['key']
        if not pilot and complete(out):
            results.append(dict(key=run['key'], cell=run['cell'], state='complete_existing'))
            continue
        if out.exists():
            archive = root / 'attempts' / label / ('origin-dmb-' + run['cell'])
            archive.mkdir(parents=True, exist_ok=True)
            out.rename(archive / (run['key'] + '_' + str(time.time_ns())))
        out.mkdir(parents=True)
        cmd = command(run, out, data)
        atomic_json(out / 'launch.json', dict(command=cmd, slurm_job=os.getenv('SLURM_JOB_ID'),
                   node=os.uname().nodename, time=time.time(), pilot=pilot,
                   gpu=os.getenv('ORIGIN_GPU_NAME'), partition=os.getenv('SLURM_JOB_PARTITION')))
        log = open(out / 'process.log', 'w')
        proc = subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        active.append(dict(proc=proc, log=log, run=run, out=out, start=time.monotonic(), observations=[]))
    try:
        while active:
            for item in active[:]:
                proc, out = item['proc'], item['out']
                recs = records(out)
                if recs and (not item['observations'] or recs[-1]['epoch'] != item['observations'][-1]['epoch']):
                    item['observations'].append(dict(epoch=recs[-1]['epoch'], elapsed=time.monotonic() - item['start']))
                profiled = pilot and len(recs) >= 2
                timed_out = pilot and time.monotonic() - item['start'] > 1200
                if proc.poll() is None and (profiled or timed_out):
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=30)
                if proc.poll() is None:
                    continue
                item['log'].close()
                elapsed = time.monotonic() - item['start']
                rec = recs[-1] if recs else {}
                state = ('profiled' if profiled else 'pilot_timeout') if pilot else (
                    'complete' if complete(out) and proc.returncode == 0 else 'incomplete')
                result = dict(cell=item['run']['cell'], key=item['run']['key'], state=state,
                              returncode=proc.returncode, elapsed_seconds=elapsed,
                              epoch=rec.get('epoch'), mem_gb=rec.get('mem_gb'),
                              acc=rec.get('env1_in_acc'), batch_size=item['run']['batch_size'],
                              augment_type=item['run']['augment_type'], use_amp=item['run']['use_amp'],
                              observations=item['observations'])
                atomic_json(out / 'execution.json', result)
                print(json.dumps(result), flush=True)
                results.append(result)
                active.remove(item)
            if active:
                time.sleep(2)
    finally:
        for item in active:
            if item['proc'].poll() is None:
                os.killpg(item['proc'].pid, signal.SIGTERM)
            item['log'].close()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['manifest', 'pilot', 'worker', 'audit'])
    ap.add_argument('--root', required=True, type=Path)
    ap.add_argument('--data', type=Path)
    ap.add_argument('--index', type=int, default=0)
    ap.add_argument('--pilot-kind', choices=['conv', 'resnet', 'large', 'dense4', 'dense8', 'aug8'], default='conv')
    args = ap.parse_args()
    root = args.root
    if args.mode == 'manifest':
        print(f'Created {len(manifest(root))} runs')
        return
    runs = json.loads((root / 'metadata/manifest.json').read_text())
    if args.mode == 'pilot':
        if args.pilot_kind.startswith('dense'):
            trials = [1] if args.pilot_kind == 'dense4' else [1, 2]
            selected = [r for r in runs if r['hparams_seed'] == 0 and r['trial_seed'] in trials]
        elif args.pilot_kind == 'aug8':
            selected = []
            for c in CELLS:
                for aug in ['RandAugErasing', 'AutoAug']:
                    candidates = [r for r in runs if r['cell'] == c and r['augment_type'] == aug]
                    selected.append(min(candidates, key=lambda r: abs(r['batch_size'] - 512)))
        elif args.pilot_kind == 'large':
            candidates = [r for r in runs if r['cell'] == 'cifar100-resnet' and r['use_amp'] == 'False']
            selected = [max(candidates, key=lambda r: r['batch_size'])]
        else:
            cells = CELLS[:2] if args.pilot_kind == 'conv' else CELLS[2:]
            selected = [next(r for r in runs if r['cell'] == c and r['hparams_seed'] == 0 and r['trial_seed'] == 0) for c in cells]
        results = execute(selected, root, args.data, pilot=True, label=args.pilot_kind)
        atomic_json(root / f'metadata/pilot_{args.pilot_kind}.json', results)
        if any(r['state'] != 'profiled' for r in results):
            sys.exit(1)
    elif args.mode == 'worker':
        batches = json.loads((root / 'metadata/batches.json').read_text())
        selected = [runs[i] for i in batches[args.index]]
        results = execute(selected, root, args.data, label=f'batch{args.index}')
        # Retry runtime failures once and retain NaN outcomes.
        for result in list(results):
            if result['state'] != 'incomplete':
                continue
            run = next(r for r in selected if r['cell'] == result['cell'] and r['key'] == result['key'])
            out = root / 'results' / ('origin-dmb-' + run['cell']) / run['key']
            recs = records(out)
            if recs and not math.isfinite(recs[-1].get('loss', float('nan'))):
                continue
            results.extend(execute([run], root, args.data, label=f'retry{args.index}'))
        atomic_json(root / f'metadata/batch_{args.index}.json', results)
        if any(not complete(root / 'results' / ('origin-dmb-' + r['cell']) / r['key']) for r in selected):
            sys.exit(1)
    else:
        counts = collections.defaultdict(collections.Counter)
        for run in runs:
            out = root / 'results' / ('origin-dmb-' + run['cell']) / run['key']
            state = 'complete' if complete(out) else ('incomplete' if out.exists() else 'not_started')
            counts[run['cell']][state] += 1
        atomic_json(root / 'metadata/progress.json', counts)
        print(json.dumps(counts, indent=2))
        subprocess.run([sys.executable, str(BASE / 'scripts/compare_to_reference.py'),
                        '--new_root', str(root / 'results'), '--csv', str(root / 'delta.csv')], check=True)


if __name__ == '__main__':
    main()
