# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""Command launchers for domainbed.scripts.sweep: each takes a list of commands, every command a list of arguments,
and runs them without a shell (subprocess.Popen(cmd_list)), serially or over the visible GPUs."""

import os
import subprocess
import sys
import time


def _as_list(cmd):
    if isinstance(cmd, (list, tuple)):
        return [str(c) for c in cmd]
    raise TypeError("commands must be argument lists, not shell strings: %r" % (cmd,))


def _check_failures(failures):
    if failures:
        code, args = failures[0]
        raise RuntimeError(f"{len(failures)} training job(s) failed. First failure (exit {code}): {args!r}")


def local_launcher(commands):
    """Run the commands one after the other on this machine."""
    failures = []
    for cmd in commands:
        result = subprocess.run(_as_list(cmd), check=False)
        if result.returncode:
            failures.append((result.returncode, result.args))
    _check_failures(failures)


def dummy_launcher(commands):
    """Print the commands instead of running them."""
    for cmd in commands:
        print('Dummy launcher:', _as_list(cmd))


def debug_launcher(commands):
    """Run the commands in this process (python -m domainbed.scripts.train ...), so that a debugger can attach."""
    import runpy
    for cmd in commands:
        cmd = _as_list(cmd)
        if len(cmd) < 3 or cmd[1] != '-m':
            raise ValueError("the debug launcher runs `python -m <module> ...` commands only")
        sys.argv = cmd[2:]
        runpy.run_module(cmd[2], run_name='__main__')


def _visible_gpus():
    try:
        gpus = [x for x in os.environ['CUDA_VISIBLE_DEVICES'].split(',') if x != '']
    except KeyError:
        import torch
        gpus = [str(x) for x in range(torch.cuda.device_count())]
    return gpus or ['0']


def multi_gpu_launcher(commands):
    """One command at a time per visible GPU."""
    return multi_task_multi_gpu_launcher(commands, num_task_per_gpu=1)


def multi_task_multi_gpu_launcher(commands, num_task_per_gpu=3):
    """Up to `num_task_per_gpu` commands at a time on each visible GPU (CUDA_VISIBLE_DEVICES is set per command)."""
    if num_task_per_gpu < 1:
        raise ValueError("num_task_per_gpu must be positive")
    commands = [_as_list(c) for c in commands]
    gpus = _visible_gpus()
    procs = {g: [] for g in gpus}
    failures = []
    while commands or any(procs.values()):
        for g in gpus:
            running = []
            for process in procs[g]:
                code = process.poll()
                if code is None:
                    running.append(process)
                elif code:
                    failures.append((code, process.args))
            procs[g] = running
            while commands and len(procs[g]) < num_task_per_gpu:
                env = os.environ.copy(); env['CUDA_VISIBLE_DEVICES'] = str(g)
                procs[g].append(subprocess.Popen(commands.pop(0), env=env))
        if any(procs.values()):
            time.sleep(1)
    _check_failures(failures)


REGISTRY = {
    'local': local_launcher,
    'dummy': dummy_launcher,
    'multi_gpu': multi_gpu_launcher,
    'multi_task_multi_gpu': multi_task_multi_gpu_launcher,
    'debug': debug_launcher,
}
