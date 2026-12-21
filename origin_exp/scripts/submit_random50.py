"""Snapshot the source and submit the Random-50 sweep in GPU batches."""
import argparse
import hashlib
import json
import random
import shutil
import subprocess
from pathlib import Path

from origin_jobs import BASE, atomic_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--submit', action='store_true')
    ap.add_argument('--max-gpus', type=int, default=32)
    ap.add_argument('--time', default='00:45:00')
    ap.add_argument('--account', required=True, help='Your Slurm allocation account')
    ap.add_argument('--partition', required=True, help='Your Slurm GPU partition(s)')
    args = ap.parse_args()
    root = args.root
    if (root / 'metadata/submission.json').exists():
        raise RuntimeError('Already submitted: inspect existing jobs before any additional submission')
    runs = json.loads((root / 'metadata/manifest.json').read_text())
    ordered = sorted(range(len(runs)), key=lambda i: (runs[i]['cell'], runs[i]['augment_type'], runs[i]['batch_size'],
                                                     runs[i]['key'], runs[i]['subset_seed']))
    batches, batch, memory = [], [], 0.0
    for i in ordered:
        estimate = 1.0 + .003 * runs[i]['batch_size']
        if batch and (len(batch) == 8 or memory + estimate > 30):
            batches.append(batch)
            batch, memory = [], 0.0
        batch.append(i)
        memory += estimate
    if batch:
        batches.append(batch)
    random.Random(20260907).shuffle(batches)
    assert sorted(i for batch in batches for i in batch) == list(range(3600))
    atomic_json(root / 'metadata/batches.json', batches)
    source = root / 'source'
    if source.exists():
        # A dry-run may already have frozen source. Refuse silent overwrite.
        for folder in ['code', 'scripts', 'reference']:
            for path in (BASE / folder).rglob('*'):
                if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc':
                    target = source / path.relative_to(BASE)
                    assert target.read_bytes() == path.read_bytes(), str(path)
    else:
        for folder in ['code', 'scripts', 'reference']:
            shutil.copytree(BASE / folder, source / folder, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    atomic_json(root / 'metadata/source_sha256.json',
                {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in source.rglob('*') if p.is_file()})
    export = f'ALL,RANDOM50_ROOT={root},RANDOM50_CODE={source}'
    command = ['sbatch', '--parsable', f'--account={args.account}', f'--partition={args.partition}',
               '--gpus-per-node=1', '--cpus-per-task=8', '--mem=16G', f'--time={args.time}',
               f'--array=0-{len(batches)-1}%{args.max_gpus}', '--job-name=random50-full',
               f'--output={root}/logs/full-%A_%a.log', f'--export={export}',
               str(source / 'scripts/random50.slurm'), 'worker']
    plan = dict(runs=3600, subsets=3, batches=len(batches), max_gpus=args.max_gpus, max_processes_per_gpu=8,
                gpu_memory_budget_gib=30, time_limit=args.time, batch_size_changed=False,
                batch_sizes={str(n): sum(len(b)==n for b in batches) for n in sorted(set(map(len,batches)))},
                command=command)
    atomic_json(root / 'metadata/submission_plan.json', plan)
    print(json.dumps(plan, indent=2))
    if not args.submit:
        return
    plan['array_job_id'] = subprocess.check_output(command,text=True).strip().split(';')[0]
    atomic_json(root / 'metadata/submission.json', plan)
    collector = ['sbatch', '--parsable', f'--account={args.account}', f'--partition={args.partition}',
                 '--gpus-per-node=1', '--cpus-per-task=1', '--mem=4G', '--time=00:10:00',
                 f"--dependency=afterany:{plan['array_job_id']}", '--job-name=random50-collect',
                 f'--output={root}/logs/collect-%j.log', f'--export={export}',
                 str(source / 'scripts/collect_random50.slurm')]
    plan['collector_job_id'] = subprocess.check_output(collector,text=True).strip().split(';')[0]
    atomic_json(root / 'metadata/submission.json', plan)
    print('Submitted', plan['array_job_id'], 'collector', plan['collector_job_id'])


if __name__ == '__main__':
    main()
