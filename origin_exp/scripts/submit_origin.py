"""Snapshot the source, balance batches and submit the full-data sweep."""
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
    ap.add_argument('--tasks-per-gpu', type=int, default=8)
    ap.add_argument('--max-gpus', type=int, default=32)
    ap.add_argument('--time', default='04:00:00')
    ap.add_argument('--submit', action='store_true')
    ap.add_argument('--account', required=True, help='Your Slurm allocation account')
    ap.add_argument('--partition', required=True, help='Your Slurm GPU partition(s)')
    args = ap.parse_args()
    root = args.root
    if (root / 'metadata/submission.json').exists():
        raise RuntimeError('This experiment already has a submission; inspect it before resubmitting.')
    runs = json.loads((root / 'metadata/manifest.json').read_text())
    # Group runs by transform cost and shuffle batches independently of training seeds.
    def order(i):
        r = runs[i]
        return (r['augment_type'] or '', r['batch_size'], r['cell'], r['key'])
    ordered = sorted(range(len(runs)), key=order)
    batches, batch, memory = [], [], 0.0
    for i in ordered:
        # Estimate per-run memory when packing a GPU batch.
        estimate = 1.0 + 0.003 * runs[i]['batch_size']
        if batch and (len(batch) == args.tasks_per_gpu or memory + estimate > 30.0):
            batches.append(batch)
            batch, memory = [], 0.0
        batch.append(i)
        memory += estimate
    if batch:
        batches.append(batch)
    random.Random(20260907).shuffle(batches)
    assert sorted(i for b in batches for i in b) == list(range(1200))
    assert all(1 <= len(b) <= args.tasks_per_gpu for b in batches)
    atomic_json(root / 'metadata/batches.json', batches)
    source = root / 'source'
    if not source.exists():
        for folder in ['code', 'scripts', 'reference']:
            shutil.copytree(BASE / folder, source / folder,
                            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    hashes = {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(source.rglob('*')) if p.is_file()}
    atomic_json(root / 'metadata/source_sha256.json', hashes)
    command = ['sbatch', '--parsable', f'--account={args.account}',
               f'--partition={args.partition}', '--gpus-per-node=1',
               f'--cpus-per-task={args.tasks_per_gpu}', f'--mem={max(8, args.tasks_per_gpu * 2)}G',
               f'--time={args.time}', f'--array=0-{len(batches)-1}%{args.max_gpus}',
               '--job-name=origin-full', f'--output={root}/logs/full-%A_%a.log',
               f'--export=ALL,ORIGIN_CODE={source},ORIGIN_ROOT={root}', str(source / 'scripts/origin.slurm'), 'worker']
    plan = dict(runs=len(runs), batches=len(batches), tasks_per_gpu=args.tasks_per_gpu,
                batch_sizes={str(n): sum(len(b) == n for b in batches) for n in sorted(set(map(len, batches)))},
                gpu_memory_budget_gib=30,
                max_gpus=args.max_gpus, time_limit=args.time, source=str(source), command=command)
    atomic_json(root / 'metadata/submission_plan.json', plan)
    print(json.dumps(plan, indent=2))
    if not args.submit:
        return
    jobid = subprocess.check_output(command, text=True).strip().split(';')[0]
    # Persist the array ID immediately, even if collector submission fails.
    plan['array_job_id'] = jobid
    atomic_json(root / 'metadata/submission.json', plan)
    collector = ['sbatch', '--parsable', f'--account={args.account}',
                 f'--partition={args.partition}', '--gpus-per-node=1',
                 '--cpus-per-task=1', '--mem=1G', '--time=00:05:00',
                 f'--dependency=afterany:{jobid}', '--job-name=origin-compare',
                 f'--output={root}/logs/compare-%j.log', f'--export=ALL,ORIGIN_CODE={source},ORIGIN_ROOT={root}', str(source / 'scripts/collect_origin.slurm')]
    plan['collector_job_id'] = subprocess.check_output(collector, text=True).strip().split(';')[0]
    atomic_json(root / 'metadata/submission.json', plan)
    print('Submitted:', plan['array_job_id'], 'collector:', plan['collector_job_id'])


if __name__ == '__main__':
    main()
