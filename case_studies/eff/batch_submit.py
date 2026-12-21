#!/usr/bin/env python3
"""Submit the ten scaling configurations; preview commands unless --submit is set."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_path', required=True)
    parser.add_argument('--val_path', required=True)
    parser.add_argument('--partition', required=True, help='Your cluster partition')
    parser.add_argument('--root_dir', default='./outputs/eff')
    parser.add_argument('--log_dir', default='./slurm_logs')
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--submit', action='store_true')
    args = parser.parse_args()
    project = Path(__file__).resolve().parent
    log_dir = Path(args.log_dir).resolve()
    if args.submit:
        log_dir.mkdir(parents=True, exist_ok=True)
    for i in range(10):
        training = [args.python, str(project / 'legacy' / 'main1.py'),
                    '--data_path', str(Path(args.data_path).resolve()),
                    '--val_path', str(Path(args.val_path).resolve()),
                    '--root_dir', str(Path(args.root_dir).resolve()),
                    '--config_idx', str(i), '--batch_size', '512',
                    '--epochs', '300', '--lr', '0.01', '--optimizer', 'adamw',
                    '--label_smoothing', '0.1', '--k', '5']
        command = ['sbatch', '--nodes=1', '--ntasks-per-node=1',
                   '--cpus-per-task=8', f'--partition={args.partition}',
                   '--time=48:00:00', '--mem-per-gpu=64GB', '--gres=gpu:1',
                   f'--job-name=effnet_config_{i}',
                   f'--output={log_dir}/config_{i}_%j.out',
                   f'--error={log_dir}/config_{i}_%j.err',
                   '--wrap', shlex.join(training)]
        print(shlex.join(command))
        if args.submit:
            subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
