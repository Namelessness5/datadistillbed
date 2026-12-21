"""Submit a verified new training horizon on the frozen Random-50 subsets."""
import argparse
import csv
import datetime
import hashlib
import json
import random
import subprocess
from pathlib import Path

from audit_actual_hparams import META, matches
from collect_random50 import expected_reference_value
from origin_jobs import BASE, atomic_json, records
from random50_jobs import output_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--submit', action='store_true')
    ap.add_argument('--account', required=True, help='Your Slurm allocation account')
    ap.add_argument('--partition', required=True, help='Your Slurm GPU partition(s)')
    args = ap.parse_args()
    root = args.root
    assert not (root/'metadata/submission.json').exists(), 'Already submitted'
    assert json.loads((root/'metadata/preflight_verification.json').read_text())['status'] == 'passed'
    runs = json.loads((root/'metadata/manifest.json').read_text())
    epochs = runs[0]['epochs']
    assert len(runs) == 3600 and all(r['epochs'] == epochs for r in runs)
    pilots = json.loads((root/'metadata/pilot_summary.json').read_text())
    assert len(pilots) == 8 and all(p['state'] == 'profiled' for p in pilots), pilots
    checks = 0
    estimates = []
    for p in pilots:
        ref = next(r for r in csv.DictReader(open(BASE/'reference'/f'hparams_{p["cell"].replace("-", "_")}.csv'))
                   if (int(r['hparams_seed']), int(r['trial_seed'])) == (p['hparams_seed'], p['trial_seed']))
        for rec in records(output_path(root, p, pilot=True)):
            for field in set(ref)-META:
                assert matches(rec['hparams'].get(field), expected_reference_value(field, ref, epochs)), (p, field)
                checks += 1
            for field in ['seed', 'hparams_seed', 'trial_seed', 'dataset', 'epochs']:
                assert rec['args'][field] == p[field], (p, field)
            assert rec['hparams']['epochs'] == epochs
        obs = p['observations']
        seconds_per_epoch = (obs[-1]['elapsed']-obs[0]['elapsed'])/(obs[-1]['epoch']-obs[0]['epoch'])
        estimates.append(dict(cell=p['cell'], key=p['key'], seconds_per_epoch=seconds_per_epoch,
                              estimated_full_seconds=seconds_per_epoch*epochs, mem_gb=p['mem_gb']))
    atomic_json(root/'metadata/pilot_verification.json', dict(status='passed', reference_field_checks=checks,
                epochs=epochs, estimates=estimates))
    for name, digest in json.loads((root/'metadata/source_sha256.json').read_text()).items():
        assert hashlib.sha256((BASE/name).read_bytes()).hexdigest() == digest, name
    batches, groups = [], []
    for dataset in ['CIFAR10', 'CIFAR100']:
        ordered = sorted((i for i, r in enumerate(runs) if r['dataset'] == dataset),
                         key=lambda i: (runs[i]['cell'], runs[i]['augment_type'], runs[i]['batch_size'],
                                        runs[i]['key'], runs[i]['subset_seed']))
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
        groups.append(dict(dataset=dataset, start=start, end=len(batches)-1, max_gpus=32,
                           time_limit='00:15:00' if dataset == 'CIFAR10' else '00:45:00'))
    assert sorted(i for b in batches for i in b) == list(range(3600))
    atomic_json(root/'metadata/batches.json', batches)
    export = f'ALL,RANDOM50_ROOT={root},RANDOM50_CODE={BASE}'
    partitions = args.partition
    commands = []
    for g in groups:
        commands.append(['sbatch', '--parsable', f'--account={args.account}', f'--partition={partitions}',
                         '--gpus-per-node=1', '--cpus-per-task=8', '--mem=16G', '--requeue',
                         f'--time={g["time_limit"]}', f'--array={g["start"]}-{g["end"]}%32',
                         f'--job-name=random50-e{epochs}-{g["dataset"].lower()}',
                         f'--output={root}/logs/full-%A_%a.log', f'--export={export}',
                         str(BASE/'scripts/random50.slurm'), 'worker'])
    plan = dict(epochs=epochs, runs=3600, subsets=3, batches=len(batches), groups=groups, max_gpus=64,
                max_processes_per_gpu=8, memory_budget_gib=30, commands=commands,
                timestamp=datetime.datetime.now().astimezone().isoformat(), array_job_ids=[])
    atomic_json(root/'metadata/submission_plan.json', plan)
    print(json.dumps(plan, indent=2), flush=True)
    if not args.submit:
        return
    for cmd in commands:
        plan['array_job_ids'].append(subprocess.check_output(cmd, text=True).strip().split(';')[0])
        atomic_json(root/'metadata/submission.json', plan)
    collect = ['sbatch', '--parsable', f'--account={args.account}', f'--partition={partitions}',
               '--gpus-per-node=1', '--cpus-per-task=1', '--mem=4G', '--time=00:10:00', '--requeue',
               '--dependency=afterany:'+':'.join(plan['array_job_ids']), f'--job-name=random50-e{epochs}-collect',
               f'--output={root}/logs/collect-%j.log', f'--export={export}',
               str(BASE/'scripts/collect_random50.slurm')]
    plan['collector_command'] = collect
    plan['collector_job_id'] = subprocess.check_output(collect, text=True).strip().split(';')[0]
    atomic_json(root/'metadata/submission.json', plan)
    print('Submitted', plan['array_job_ids'], 'collector', plan['collector_job_id'], flush=True)


if __name__ == '__main__':
    main()
