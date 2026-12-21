"""Release the finished CIFAR-10 array's capacity to CIFAR-100."""
import argparse
import datetime
import json
from pathlib import Path
import subprocess
import re


def queue_states(job):
    result = subprocess.run(['squeue', '-h', '-r', '-j', job, '-o', '%T'], text=True, capture_output=True)
    if result.returncode and 'invalid job id' not in result.stderr.lower():
        raise RuntimeError(result.stderr)
    return result.stdout.split()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    args = ap.parse_args()
    plan = json.loads((args.root / 'metadata/submission.json').read_text())
    small, large = plan['array_job_ids']
    small_queue = queue_states(small)
    assert not any(s in ('RUNNING', 'PENDING', 'COMPLETING', 'CONFIGURING', 'SUSPENDED') for s in small_queue), small_queue
    large_queue = queue_states(large)
    command = ['scontrol', 'update', 'JobId=' + large, 'ArrayTaskThrottle=64']
    updated = any(s in ('RUNNING', 'PENDING', 'CONFIGURING') for s in large_queue)
    update_warning = None
    if updated:
        update = subprocess.run(command, text=True, capture_output=True)
        if update.returncode:
            # Updating an array can succeed for live elements but return an
            # error for already completed elements. Verify the actual limit.
            ids = subprocess.run(['squeue', '-h', '-r', '-j', large, '-t', 'R,PD,CF', '-o', '%i'],
                                 text=True, capture_output=True)
            active_ids = ids.stdout.split()
            if active_ids:
                actual = subprocess.check_output(['scontrol', 'show', 'job', active_ids[0], '-o'], text=True)
                match = re.search(r'ArrayTaskThrottle=(\d+)', actual)
                if not match or int(match.group(1)) != 64:
                    raise RuntimeError(update.stderr or update.stdout)
            elif queue_states(large):
                raise RuntimeError(update.stderr or update.stdout)
            update_warning = (update.stderr + update.stdout).strip()
    result = dict(timestamp=datetime.datetime.now().astimezone().isoformat(), cifar10_job=small,
                  cifar100_job=large, previous_cifar100_limit=32, new_cifar100_limit=64,
                  updated=updated, command=command, update_warning=update_warning,
                  reason='CIFAR-10 array ended; keep up to 64 downstream GPUs available to remaining CIFAR-100 runs')
    (args.root / 'metadata/downstream_concurrency_update.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
