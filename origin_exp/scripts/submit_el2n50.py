"""Submit frozen, verified EL2N IPC50 runs as short dataset-specific arrays."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import random
import subprocess

from origin_jobs import BASE, atomic_json
from audit_actual_hparams import META, matches
from origin_jobs import records
from el2n50_jobs import output_path
import csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--submit', action='store_true')
    ap.add_argument('--account', required=True, help='Your Slurm allocation account')
    ap.add_argument('--partition', required=True, help='Your Slurm GPU partition(s)')
    args = ap.parse_args()
    root = args.root
    if (root / 'metadata/submission.json').exists():
        raise RuntimeError('Already submitted; inspect active jobs before any further submission')
    assert json.loads((root/'metadata/preflight_verification.json').read_text())['status'] == 'passed'
    pilot = json.loads((root/'metadata/pilot_summary.json').read_text())
    assert len(pilot) == 8 and all(r['state'] == 'profiled' for r in pilot)
    checks = 0
    for run in pilot:
        refs = list(csv.DictReader(open(BASE/'reference'/f'hparams_{run["cell"].replace("-", "_")}.csv')))
        ref = next(r for r in refs if (int(r['hparams_seed']), int(r['trial_seed'])) == (run['hparams_seed'],run['trial_seed']))
        for record in records(output_path(root, run, pilot=True)):
            for field in set(ref)-META:
                assert matches(record['hparams'].get(field), ref[field]), (run, field)
                checks += 1
            for field in ['seed','hparams_seed','trial_seed','dataset']:
                assert record['args'][field] == run[field]
    atomic_json(root/'metadata/pilot_verification.json', dict(status='passed', reference_field_checks=checks))
    # Refuse mutated code between snapshot creation and submission.
    hashes = json.loads((root/'metadata/source_sha256.json').read_text())
    for name, digest in hashes.items():
        assert hashlib.sha256((BASE/name).read_bytes()).hexdigest() == digest, name
    runs = json.loads((root/'metadata/manifest.json').read_text())
    batches, groups = [], []
    for dataset in ['CIFAR10','CIFAR100']:
        ordered = sorted((i for i,r in enumerate(runs) if r['dataset'] == dataset),
                         key=lambda i: (runs[i]['cell'],runs[i]['augment_type'],runs[i]['batch_size'],runs[i]['key'],runs[i]['subset_seed']))
        local, batch, memory = [], [], 0.
        for i in ordered:
            estimate = 1. + .003*runs[i]['batch_size']
            if batch and (len(batch) == 8 or memory + estimate > 30):
                local.append(batch)
                batch, memory = [], 0.
            batch.append(i)
            memory += estimate
        if batch:
            local.append(batch)
        random.Random(20260908).shuffle(local)
        start = len(batches)
        batches.extend(local)
        groups.append(dict(dataset=dataset,start=start,end=len(batches)-1,
                           time_limit='00:15:00' if dataset=='CIFAR10' else '00:30:00',max_gpus=32))
    assert sorted(i for batch in batches for i in batch) == list(range(3600))
    atomic_json(root/'metadata/batches.json',batches)
    export = f'ALL,EL2N50_ROOT={root},EL2N50_CODE={BASE}'
    partitions = args.partition
    commands = []
    for group in groups:
        cmd = ['sbatch','--parsable',f'--account={args.account}',f'--partition={partitions}',
               '--gpus-per-node=1','--cpus-per-task=8','--mem=16G','--requeue',
               f'--time={group["time_limit"]}',f'--array={group["start"]}-{group["end"]}%32',
               f'--job-name=el2n50-{group["dataset"].lower()}',f'--output={root}/logs/full-%A_%a.log',
               f'--export={export}',str(BASE/'scripts/el2n50.slurm'),'worker']
        commands.append(cmd)
    plan = dict(runs=3600,subsets=3,batches=len(batches),groups=groups,max_gpus=64,
                processes_per_gpu_max=8,memory_budget_gib=30,commands=commands,
                timestamp=datetime.datetime.now().astimezone().isoformat(),array_job_ids=[])
    atomic_json(root/'metadata/submission_plan.json',plan)
    print(json.dumps(plan,indent=2),flush=True)
    if not args.submit:
        return
    for cmd in commands:
        job = subprocess.check_output(cmd,text=True).strip().split(';')[0]
        plan['array_job_ids'].append(job)
        atomic_json(root/'metadata/submission.json',plan)
    cmd = ['sbatch','--parsable',f'--account={args.account}',f'--partition={partitions}',
           '--gpus-per-node=1','--cpus-per-task=1','--mem=4G','--time=00:10:00','--requeue',
           '--dependency=afterany:'+':'.join(plan['array_job_ids']),'--job-name=el2n50-collect',
           f'--output={root}/logs/collect-%j.log',f'--export={export}',str(BASE/'scripts/collect_el2n50.slurm')]
    plan['collector_command']=cmd
    plan['collector_job_id']=subprocess.check_output(cmd,text=True).strip().split(';')[0]
    atomic_json(root/'metadata/submission.json',plan)
    print('Submitted',plan['array_job_ids'],'collector',plan['collector_job_id'],flush=True)


if __name__ == '__main__':
    main()
