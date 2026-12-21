# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""Launch one training run per hyperparameter and trial seed pair.

Each run directory is named by a hash of its arguments. A done marker skips
completed runs. Use --train_arg KEY=VALUE and --train_flag FLAG to pass extra
arguments to the trainer.
"""

import argparse
import copy
import hashlib
import json
import os
import shutil
import sys

import numpy as np
import tqdm

from domainbed import datasets
from domainbed.lib import misc
from domainbed.scripts import command_launchers


class Job:
    NOT_LAUNCHED = 'Not launched'
    INCOMPLETE = 'Incomplete'
    DONE = 'Done'

    def __init__(self, train_args, sweep_output_dir, extra_args=(), extra_flags=()):
        # the identity of a run is everything the trainer receives: the base arguments and the extra arguments and flags
        identity = dict(train_args, _extra_args=sorted((str(k), str(v)) for k, v in extra_args), _extra_flags=sorted(str(f) for f in extra_flags))
        args_str = json.dumps(identity, sort_keys=True)
        args_hash = hashlib.md5(args_str.encode('utf-8')).hexdigest()
        self.output_dir = os.path.join(sweep_output_dir, args_hash)
        self.train_args = copy.deepcopy(train_args)
        self.train_args['output_dir'] = self.output_dir
        command = [sys.executable, '-m', 'domainbed.scripts.train']
        for k, v in sorted(self.train_args.items()):
            if isinstance(v, list):
                command.append(f'--{k}'); command.extend(str(v_) for v_ in v)
            else:
                command.append(f'--{k}'); command.append(str(v))
        for k, v in extra_args:
            command += [f'--{k}', str(v)]
        for flag in extra_flags:
            command.append(f'--{flag}')
        self.command = command
        if os.path.exists(os.path.join(self.output_dir, 'done')):
            self.state = Job.DONE
        elif os.path.exists(self.output_dir):
            self.state = Job.INCOMPLETE
        else:
            self.state = Job.NOT_LAUNCHED

    def __str__(self):
        info = (self.train_args['dataset'], self.train_args['hparams_seed'], self.train_args['trial_seed'])
        return '{}: {} {}'.format(self.state, self.output_dir, info)

    @staticmethod
    def launch(jobs, launcher_fn):
        print('Launching...')
        jobs = jobs.copy()
        np.random.shuffle(jobs)
        for job in tqdm.tqdm(jobs, leave=False):
            os.makedirs(job.output_dir, exist_ok=True)
        launcher_fn([job.command for job in jobs])
        print(f'Launched {len(jobs)} jobs!')

    @staticmethod
    def delete(jobs):
        for job in jobs:
            shutil.rmtree(job.output_dir)
        print(f'Deleted {len(jobs)} jobs!')


def make_args_list(n_trials, dataset, algorithm, n_hparams_from, n_hparams, epochs, data_dir, checkpoints, hparams):
    args_list = []
    for trial_seed in range(n_trials):
        for hparams_seed in range(n_hparams_from, n_hparams):
            train_args = dict(dataset=dataset, algorithm=algorithm, test_envs=[1], hparams_seed=hparams_seed,
                              trial_seed=trial_seed, data_dir=data_dir, epochs=epochs,
                              seed=misc.seed_hash(dataset, algorithm, [1], hparams_seed, trial_seed))
            if checkpoints is not None:
                train_args['checkpoints'] = checkpoints
            if hparams is not None:
                train_args['hparams'] = hparams
            args_list.append(train_args)
    return args_list


def ask_for_confirmation():
    response = input('Are you sure? (y/n) ')
    if not response.lower().strip()[:1] == "y":
        print('Nevermind!')
        exit(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run a sweep')
    parser.add_argument('command', choices=['launch', 'delete_incomplete'])
    parser.add_argument('--dataset', type=str, required=True, choices=datasets.DATASETS)
    parser.add_argument('--algorithm', type=str, default='ERM')
    parser.add_argument('--n_hparams_from', type=int, default=0)
    parser.add_argument('--n_hparams', type=int, default=100)
    parser.add_argument('--n_trials', type=int, default=3)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--epochs', type=int, required=True)
    parser.add_argument('--checkpoints', type=int, default=None)
    parser.add_argument('--hparams', type=str, default=None, help='cell configuration file')
    parser.add_argument('--command_launcher', type=str, default='local', choices=sorted(command_launchers.REGISTRY))
    parser.add_argument('--num_task_per_gpu', type=int, default=3)
    parser.add_argument('--skip_confirmation', action='store_true')
    parser.add_argument('--train_arg', action='append', default=[], help='KEY=VALUE passed to the trainer as --KEY VALUE')
    parser.add_argument('--train_flag', action='append', default=[], help='FLAG passed to the trainer as --FLAG')
    args = parser.parse_args()

    args_list = make_args_list(args.n_trials, args.dataset, args.algorithm, args.n_hparams_from, args.n_hparams,
                               args.epochs, args.data_dir, args.checkpoints, args.hparams)
    extra = [tuple(a.split('=', 1)) for a in args.train_arg]
    jobs = [Job(train_args, args.output_dir, extra, args.train_flag) for train_args in args_list]
    for job in jobs:
        print(job)
    print("{} jobs: {} done, {} incomplete, {} not launched.".format(
        len(jobs), len([j for j in jobs if j.state == Job.DONE]), len([j for j in jobs if j.state == Job.INCOMPLETE]),
        len([j for j in jobs if j.state == Job.NOT_LAUNCHED])))

    if args.command == 'launch':
        to_launch = [j for j in jobs if j.state == Job.NOT_LAUNCHED]
        print(f'About to launch {len(to_launch)} jobs.')
        if not args.skip_confirmation:
            ask_for_confirmation()
        launcher_fn = command_launchers.REGISTRY[args.command_launcher]
        if args.command_launcher == "multi_task_multi_gpu":
            from functools import partial
            launcher_fn = partial(launcher_fn, num_task_per_gpu=args.num_task_per_gpu)
        Job.launch(to_launch, launcher_fn)
    elif args.command == 'delete_incomplete':
        to_delete = [j for j in jobs if j.state == Job.INCOMPLETE]
        print(f'About to delete {len(to_delete)} jobs.')
        if not args.skip_confirmation:
            ask_for_confirmation()
        Job.delete(to_delete)
