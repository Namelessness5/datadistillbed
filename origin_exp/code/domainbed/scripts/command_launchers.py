# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved

"""
A command launcher launches a list of commands on a cluster; implement your own
launcher to add support for your cluster. We've provided an example launcher
which runs all commands serially on the local machine.
"""

import subprocess
import time
import torch
import os
import sys
import runpy
import shlex

def debug_launcher(commands):
    """Launch commands serially and in python so we can debug."""
    for cmd in commands:
        # 将字符串解析成参数列表
        args = shlex.split(cmd)

        # 设置 sys.argv，模拟命令行参数（注意去掉 "python" 和 "-m"）
        sys.argv = args[2:]

        # 使用 run_module 启动模块（就像 python -m domainbed.scripts.train 一样）
        runpy.run_module('domainbed.scripts.train', run_name='__main__')

def local_launcher(commands):
    """Launch commands serially on the local machine."""
    for cmd in commands:
        if isinstance(cmd, list):
            subprocess.call(cmd, shell=False)
        else:
            subprocess.call(cmd, shell=True)

def dummy_launcher(commands):
    """
    Doesn't run anything; instead, prints each command.
    Useful for testing.
    """
    for cmd in commands:
        print(f'Dummy launcher: {cmd}')

def multi_gpu_launcher(commands):
    """
    Launch commands on the local machine, using all GPUs in parallel.
    """
    print('WARNING: using experimental multi_gpu_launcher.')
    try:
        # Get list of GPUs from env, split by ',' and remove empty string ''
        # To handle the case when there is one extra comma: `CUDA_VISIBLE_DEVICES=0,1,2,3, python3 ...`
        available_gpus = [x for x in os.environ['CUDA_VISIBLE_DEVICES'].split(',') if x != '']
    except Exception:
        # If the env variable is not set, we use all GPUs
        available_gpus = [str(x) for x in range(torch.cuda.device_count())]
    n_gpus = len(available_gpus)
    if not n_gpus:
        raise RuntimeError("The selected GPU launcher requires a visible GPU")
    procs_by_gpu = [None]*n_gpus

    while len(commands) > 0:
        for idx, gpu_idx in enumerate(available_gpus):
            proc = procs_by_gpu[idx]
            if (proc is None) or (proc.poll() is not None):
                # Nothing is running on this GPU; launch a command.
                cmd = commands.pop(0)
                proc_env = os.environ.copy()
                proc_env['CUDA_VISIBLE_DEVICES'] = str(gpu_idx)
                new_proc = subprocess.Popen(cmd, shell=True, env=proc_env)
                procs_by_gpu[idx] = new_proc
                break
        time.sleep(1)

    # Wait for the last few tasks to finish before returning
    for p in procs_by_gpu:
        if p is not None:
            p.wait()
            
def multi_task_multi_gpu_launcher(commands, num_task_per_gpu):
    """
    Launch commands on the local machine, using all GPUs in parallel.
    3 tasks at maximum will be lauched on each gpu simultaneously
    """
    print('WARNING: using experimental multi_task_multi_gpu_launcher.')
    try:
        # Get list of GPUs from env, split by ',' and remove empty string ''
        # To handle the case when there is one extra comma: `CUDA_VISIBLE_DEVICES=0,1,2,3, python3 ...`
        available_gpus = [x for x in os.environ['CUDA_VISIBLE_DEVICES'].split(',') if x != '']
    except Exception:
        # If the env variable is not set, we use all GPUs
        available_gpus = [str(x) for x in range(torch.cuda.device_count())]
    n_gpus = len(available_gpus)
    if not n_gpus:
        raise RuntimeError("The selected GPU launcher requires a visible GPU")
    procs_by_gpu = [[None for i in range(num_task_per_gpu)] for j in range(n_gpus)]

    print(f"Using {n_gpus} GPUs", flush=True)
    print(f"{num_task_per_gpu} tasks per gpu simultaneously", flush=True)
    while len(commands) > 0:
        for proc_idx in range(num_task_per_gpu):
            for idx, gpu_idx in enumerate(available_gpus):
                proc = procs_by_gpu[idx][proc_idx]
                if (proc is None) or (proc.poll() is not None):
                    if len(commands) > 0:
                        # Nothing is running on this GPU; launch a command.
                        cmd = commands.pop(0)
                        # Pass CUDA_VISIBLE_DEVICES via env instead of command prefix
                        # (the prefix syntax `CUDA_VISIBLE_DEVICES=X cmd` fails on Windows)
                        proc_env = os.environ.copy()
                        proc_env['CUDA_VISIBLE_DEVICES'] = str(gpu_idx)
                        # Use shell=False when cmd is a list (avoids Windows quoting issues)
                        use_shell = not isinstance(cmd, list)
                        new_proc = subprocess.Popen(cmd, shell=use_shell, env=proc_env)
                        procs_by_gpu[idx][proc_idx] = new_proc


        time.sleep(1)

    # Wait for the last few tasks to finish before returning
    for procs in procs_by_gpu:
        for p in procs:
            if p is not None:
                p.wait()


def _get_gpu_stats(gpu_idx=0):
    """Return (compute_util_pct, mem_used_pct) for given GPU, or (50, 50) on failure."""
    try:
        result = subprocess.run(
            ['nvidia-smi', f'--id={gpu_idx}',
             '--query-gpu=utilization.gpu,memory.used,memory.total',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=5
        )
        parts = result.stdout.strip().split(',')
        util = int(parts[0].strip())
        mem_pct = int(parts[1].strip()) * 100 // int(parts[2].strip())
        return util, mem_pct
    except Exception:
        return 50, 50


def gpu_aware_launcher(commands, num_task_per_gpu,
                       min_util=50, max_util=80, max_mem_pct=82,
                       max_tasks_limit=10, gpu_check_interval=5):
    """
    GPU-utilization-aware launcher that dynamically adjusts concurrency.

    Keeps GPU compute utilization in [min_util, max_util]% by raising/lowering
    concurrent task count every gpu_check_interval seconds.
    Also hard-limits on GPU memory: never starts new jobs if memory > max_mem_pct%.
    Multiple instances of this launcher (e.g. distilled + origin running in parallel)
    both see the shared GPU stats, so they naturally coordinate via the same thresholds.
    """
    try:
        available_gpus = [x for x in os.environ['CUDA_VISIBLE_DEVICES'].split(',') if x != '']
    except Exception:
        available_gpus = [str(x) for x in range(torch.cuda.device_count())]

    n_gpus = len(available_gpus)
    if not n_gpus:
        raise RuntimeError("The selected GPU launcher requires a visible GPU")
    print(f"[gpu_aware_launcher] {n_gpus} GPU(s)", flush=True)
    print(f"[gpu_aware_launcher] initial={num_task_per_gpu}, "
          f"compute={min_util}-{max_util}%, mem_limit={max_mem_pct}%, "
          f"max_tasks={max_tasks_limit}", flush=True)

    commands = list(commands)
    running: list[subprocess.Popen] = []
    gpu_slots: list[str] = []
    current_max = num_task_per_gpu
    last_check = time.time()
    last_log   = time.time()

    def _active():
        alive = [(p, g) for p, g in zip(running, gpu_slots) if p.poll() is None]
        return [p for p, _ in alive], [g for _, g in alive]

    while commands or running:
        live_procs, live_gpus = _active()
        running[:] = live_procs
        gpu_slots[:] = live_gpus

        now = time.time()

        if now - last_check >= gpu_check_interval:
            util, mem_pct = _get_gpu_stats(available_gpus[0])
            mem_pressure = mem_pct >= max_mem_pct

            if mem_pressure and current_max > max(1, len(running)):
                # Memory too high: freeze current_max at number of running tasks
                current_max = max(1, len(running))
                print(f"[gpu_aware] mem={mem_pct}% >= {max_mem_pct}%  → freeze concurrency at {current_max}", flush=True)
            elif util > max_util and current_max > 1:
                current_max -= 1
                print(f"[gpu_aware] util={util}% > {max_util}%  → reduce concurrency to {current_max}", flush=True)
            elif util < min_util and not mem_pressure and current_max < max_tasks_limit:
                current_max += 1
                print(f"[gpu_aware] util={util}% < {min_util}%, mem={mem_pct}%  → increase concurrency to {current_max}", flush=True)
            last_check = now

        if now - last_log >= 30:
            util, mem_pct = _get_gpu_stats(available_gpus[0])
            print(f"[gpu_aware] running={len(running)}/{current_max}  queued={len(commands)}  "
                  f"GPU={util}%  mem={mem_pct}%", flush=True)
            last_log = now

        # Only start new jobs if memory allows
        util_now, mem_now = _get_gpu_stats(available_gpus[0]) if len(running) < current_max and commands else (0, 0)
        while len(running) < current_max and commands and mem_now < max_mem_pct:
            cmd = commands.pop(0)
            gpu_idx = available_gpus[len(running) % n_gpus]
            proc_env = os.environ.copy()
            proc_env['CUDA_VISIBLE_DEVICES'] = str(gpu_idx)
            use_shell = not isinstance(cmd, list)
            proc = subprocess.Popen(cmd, shell=use_shell, env=proc_env)
            running.append(proc)
            gpu_slots.append(gpu_idx)
            # Re-check memory after each launch to avoid bursting past limit
            _, mem_now = _get_gpu_stats(available_gpus[0])

        time.sleep(1)

    for p in running:
        p.wait()
            
REGISTRY = {
    'local': local_launcher,
    'dummy': dummy_launcher,
    'multi_gpu': multi_gpu_launcher,
    'multi_task_multi_gpu': multi_task_multi_gpu_launcher,
    'gpu_aware': gpu_aware_launcher,
    'debug': debug_launcher
}

try:
    from domainbed import facebook
    facebook.register_command_launchers(REGISTRY)
except ImportError:
    pass