# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""Train on environment 0 and evaluate on environment 1 at each checkpoint.

The final env1_in_acc in results.jsonl is the test accuracy. Earlier attempts
are moved to results.attempt<k>.jsonl. Run metadata goes to provenance.json.
"""

import argparse
import collections
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time

import numpy as np
import PIL
import torch
import torchvision
from torch.utils.data import DataLoader

from domainbed import algorithms
from domainbed import config as cfg
from domainbed import datasets
from domainbed import teachers
from domainbed.lib import misc
from domainbed.lib import schedule


def to_python_type(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: to_python_type(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_python_type(i) for i in obj]
    return obj


def test_halves(env, seed=20260924):
    """Return stratified validation and test indices and a digest of the validation split."""
    targets = np.asarray(env.targets)
    rs = np.random.RandomState(seed)
    val, test = [], []
    for c in np.unique(targets):
        idx = np.where(targets == c)[0]
        rs.shuffle(idx)
        h = len(idx) // 2
        val += idx[:h].tolist(); test += idx[h:].tolist()
    val, test = sorted(val), sorted(test)
    assert not (set(val) & set(test)) and len(val) + len(test) == len(targets)
    return val, test, hashlib.sha256(np.asarray(val, dtype=np.int64).tobytes()).hexdigest()[:16]


def code_provenance():
    """Commit of the code that runs, and whether the tree is clean (best effort)."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out = dict(code_commit=None, code_dirty=None)
    try:
        out["code_commit"] = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20).stdout.strip() or None
        st = subprocess.run(["git", "-C", root, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, timeout=20)
        out["code_dirty"] = bool(st.stdout.strip()) if st.returncode == 0 else None
    except Exception:
        pass
    return out


class MultiEpochBatchSampler(torch.utils.data.Sampler):
    """Speed switch (--continuous_loader): the batches of all epochs from one DataLoader iterator, so that the workers
    keep prefetching across epoch boundaries. Every epoch is a fresh random permutation cut into batches exactly like
    DataLoader(shuffle=True, drop_last=False); only the random stream of the permutations differs from the default loop."""
    def __init__(self, n, batch_size, epochs, seed):
        self.n, self.bs, self.epochs = n, batch_size, epochs
        self.g = torch.Generator(); self.g.manual_seed(seed)

    def __iter__(self):
        for _ in range(self.epochs):
            perm = torch.randperm(self.n, generator=self.g).tolist()
            for i in range(0, self.n, self.bs):
                yield perm[i:i + self.bs]

    def __len__(self):
        return self.epochs * ((self.n + self.bs - 1) // self.bs)


def main():
    parser = argparse.ArgumentParser(description='Train one configuration of the benchmark')
    parser.add_argument('--data_dir', type=str, required=True, help='training folder (a distilled set, or the full training set)')
    parser.add_argument('--dataset', type=str, required=True, choices=datasets.DATASETS)
    parser.add_argument('--algorithm', type=str, default="ERM")
    parser.add_argument('--hparams', type=str, default=None, help='cell configuration: path to a JSON file, or inline JSON')
    parser.add_argument('--hparams_seed', type=int, default=0, help='0 = the default configuration, else a random draw')
    parser.add_argument('--trial_seed', type=int, default=0, help='with hparams_seed, selects the configuration')
    parser.add_argument('--seed', type=int, default=None,
                        help='seed of initialization, batch order and augmentation (NATS defaults to the sweep seed, others to 0)')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--checkpoints', '--checkpoint_freq', dest='checkpoints', type=int, default=None,
                        help='number of evaluations per run (default: the dataset constant)')
    parser.add_argument('--output_dir', type=str, default="train_output")
    parser.add_argument('--resolution', type=int, default=None, help='input size of the dataset pipeline (ImageNette: 128 or 224)')
    parser.add_argument('--expected_train_size', type=int, default=None, help='fail unless the training folder has this many images')
    parser.add_argument('--test_dir', type=str, default=None, help='test set folder (ImageNet-family datasets) or torchvision root (CIFAR)')
    parser.add_argument('--train_workers', type=int, default=int(os.environ.get('DD_TRAIN_WORKERS', 2)))
    parser.add_argument('--eval_workers', type=int, default=int(os.environ.get('DD_EVAL_WORKERS', 8)))
    parser.add_argument('--continuous_loader', action='store_true', default=os.environ.get('DD_CONTINUOUS_LOADER', '0') == '1',
                        help='use one DataLoader iterator across epochs')
    parser.add_argument('--allow_override', action='store_true', help='allow the configuration file to override sampled hyperparameters')
    parser.add_argument('--skip_train_eval', action='store_true', help='do not score the training set at checkpoints (speed only)')
    parser.add_argument('--test_halves', action='store_true',
                        help='split each class into validation (env1_out) and test (env1_in) halves')
    parser.add_argument('--stop_epoch', type=int, default=None,
                        help='evaluate and stop at this epoch while retaining the full learning-rate schedule')
    parser.add_argument('--n_steps', type=int, default=None, help='optional step cap: the run refuses to start if it would be truncated')
    parser.add_argument('--save_final_model', action='store_true', help='write the student state dict to model.pt at the end')
    # accepted for compatibility with earlier launch commands; they have no effect
    parser.add_argument('--task', type=str, default="domain_generalization", help=argparse.SUPPRESS)
    parser.add_argument('--test_envs', type=int, nargs='+', default=[1], help=argparse.SUPPRESS)
    parser.add_argument('--holdout_fraction', type=float, default=0.2, help=argparse.SUPPRESS)
    parser.add_argument('--train_test', type=str, default="True", help=argparse.SUPPRESS)
    parser.add_argument('--skip_model_save', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--save_model_every_checkpoint', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.test_envs != [1]:
        raise SystemExit("the benchmark trains on environment 0 and tests on environment 1 (--test_envs 1)")
    args.train_test = True

    os.makedirs(args.output_dir, exist_ok=True)
    sys.stdout = misc.Tee(os.path.join(args.output_dir, 'out.txt'))
    sys.stderr = misc.Tee(os.path.join(args.output_dir, 'err.txt'))
    hparams, cfg_info = cfg.resolve(args.dataset, args.hparams_seed, args.trial_seed, args.hparams, args.epochs,
                                    allow_override=args.allow_override, resolution=args.resolution)
    if args.seed is None:
        args.seed = (misc.seed_hash(args.dataset, args.algorithm, args.test_envs, args.hparams_seed, args.trial_seed)
                     if hparams["model"] == "nats" else 0)
    print(args)
    if hparams["label_protocol"] == "hard":
        cfg.assert_hard_label(hparams)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = datasets.get_dataset_class(args.dataset)(args.data_dir, [1], hparams, test_dir=args.test_dir,
                                                       expected_train_size=args.expected_train_size)
    train_set, test_set = dataset[0], dataset[1]
    pin = device == "cuda"
    if args.continuous_loader:
        sampler = MultiEpochBatchSampler(len(train_set), hparams['batch_size'], args.epochs,
                                         int(torch.empty((), dtype=torch.int64).random_().item()))
        train_loader = DataLoader(train_set, batch_sampler=sampler, num_workers=args.train_workers, pin_memory=pin)
        steps_per_epoch = len(sampler) // args.epochs
    else:
        train_loader = DataLoader(train_set, batch_size=hparams['batch_size'], num_workers=args.train_workers,
                                  persistent_workers=args.train_workers > 0, pin_memory=pin, shuffle=True)
        steps_per_epoch = len(train_loader)
    eval_loaders = [DataLoader(env, batch_size=hparams['batch_size'], num_workers=args.eval_workers, shuffle=False)
                    for env in (train_set, test_set)]
    eval_names = ['env0_in', 'env1_in']
    halves_hash = None
    if args.test_halves:
        val_idx, test_idx, halves_hash = test_halves(test_set)
        eval_loaders = [eval_loaders[0]] + [DataLoader(torch.utils.data.Subset(test_set, idx), batch_size=hparams['batch_size'],
                                                       num_workers=args.eval_workers, shuffle=False) for idx in (test_idx, val_idx)]
        eval_names = ['env0_in', 'env1_in', 'env1_out']
        print(f"test halves: validation {len(val_idx)} images (env1_out), test {len(test_idx)} images (env1_in), "
              f"validation index sha256 {halves_hash}", flush=True)

    n_steps = args.epochs * steps_per_epoch
    if args.n_steps is not None and args.n_steps < n_steps:
        raise SystemExit(f"--n_steps {args.n_steps} would truncate the run ({n_steps} steps); the benchmark trains whole epochs")
    if args.stop_epoch is not None and not (0 < args.stop_epoch <= args.epochs):
        raise SystemExit(f"--stop_epoch {args.stop_epoch} must lie in 1..{args.epochs}")
    stop_steps = n_steps if args.stop_epoch is None else args.stop_epoch * steps_per_epoch
    checkpoints = args.checkpoints if args.checkpoints is not None else dataset.CHECKPOINT_FREQ
    checkpoint_freq = max(1, n_steps // max(1, checkpoints))

    print("Environment:")
    print("\tPython: {}".format(sys.version.split(" ")[0]))
    print("\tPyTorch: {}".format(torch.__version__))
    print("\tTorchvision: {}".format(torchvision.__version__))
    print("\tCUDA: {}".format(torch.version.cuda))
    print("\tCUDNN: {}".format(torch.backends.cudnn.version()))
    print("\tNumPy: {}".format(np.__version__))
    print("\tPIL: {}".format(PIL.__version__))
    print('Args:')
    for k, v in sorted(vars(args).items()):
        print('\t{}: {}'.format(k, v))
    print('HParams:')
    for k, v in sorted(hparams.items()):
        print('\t{}: {}'.format(k, v))
    print("configuration notes:", cfg_info)
    print(schedule.describe(args.epochs, hparams))
    print(f"{n_steps} steps ({steps_per_epoch} per epoch), evaluation every {checkpoint_freq} steps and at the last step"
          + (f"; stopping after epoch {args.stop_epoch} (step {stop_steps})" if args.stop_epoch is not None else ""), flush=True)

    algorithm_class = algorithms.get_algorithm_class(args.algorithm)
    algorithm = algorithm_class(dataset.input_shape, dataset.num_classes, 1, hparams)
    algorithm.to(device)

    prov = dict(code_provenance(), started=time.ctime(),
                python=sys.version.split(" ")[0], torch=torch.__version__, torchvision=torchvision.__version__,
                numpy=np.__version__, pillow=PIL.__version__, device=device,
                gpu=(torch.cuda.get_device_name(0) if device == "cuda" else None),
                config=cfg_info, schedule=schedule.describe(args.epochs, hparams),
                n_train=len(train_set), n_test=len(test_set), steps_per_epoch=steps_per_epoch, n_steps=n_steps,
                checkpoint_every=checkpoint_freq, label_protocol=hparams["label_protocol"],
                stop_epoch=args.stop_epoch, test_halves_validation_sha256=halves_hash)
    if hparams["model"] == "nats":
        prov["nats"] = {k: hparams[k] for k in ("NAS_seed", "augment_type", "mix_type", "normalize_stats")}
        prov["nats"].update(hparams_seed=args.hparams_seed, trial_seed=args.trial_seed, seed=args.seed)
    if algorithm.tmodel is not None:
        prov["teacher_arch"] = algorithm.teacher_arch
        prov["teacher_bn_fingerprint"] = algorithm.teacher_fingerprint
        prov["teacher_test_acc_start"] = teachers.teacher_accuracy(algorithm.tmodel, eval_loaders[1], device, hparams)
        print(f"teacher test accuracy at start: {prov['teacher_test_acc_start']:.4f}", flush=True)
        if prov["teacher_test_acc_start"] < 2.0 / dataset.num_classes:
            raise RuntimeError("the teacher is at chance accuracy on the test set: wrong or untrained teacher")

    def write_provenance():
        with open(os.path.join(args.output_dir, 'provenance.json'), 'w') as f:
            json.dump(to_python_type(prov), f, indent=1, sort_keys=True)
    write_provenance()

    results_path = os.path.join(args.output_dir, 'results.jsonl')
    if os.path.exists(results_path):
        k = 1
        while os.path.exists(os.path.join(args.output_dir, f'results.attempt{k}.jsonl')):
            k += 1
        shutil.move(results_path, os.path.join(args.output_dir, f'results.attempt{k}.jsonl'))
        print(f"an earlier attempt's results.jsonl was moved to results.attempt{k}.jsonl", flush=True)
    for name in ('done',):
        p = os.path.join(args.output_dir, name)
        if os.path.exists(p):
            os.remove(p)

    checkpoint_vals = collections.defaultdict(list)
    last_results_keys = None
    nan_flag = False
    step = 0
    train_iter = iter(train_loader) if args.continuous_loader else None
    for epoch in range(args.epochs):
        batches = (next(train_iter) for _ in range(steps_per_epoch)) if args.continuous_loader else train_loader
        for x, y in batches:
            step += 1
            step_start_time = time.time()
            x = x.float().to(device)
            y = y.long().to(device)
            step_vals = algorithm.update(x, y, None)
            checkpoint_vals['step_time'].append(time.time() - step_start_time)
            for key, val in step_vals.items():
                checkpoint_vals[key].append(val)

            if (step % checkpoint_freq == 0) or (step == n_steps) or (step == stop_steps):
                results = {'step': step, 'epoch': step / steps_per_epoch, 'lr': algorithm.current_lr()}
                for key, val in checkpoint_vals.items():
                    results[key] = float(np.mean(val))
                for name, loader in zip(eval_names, eval_loaders):
                    if name == 'env0_in' and args.skip_train_eval:
                        acc = None
                    else:
                        acc = misc.accuracy(algorithm, loader, None, device)
                    results[name + '_acc'] = acc
                    if not args.test_halves:            # without the split, the out keys repeat the in keys
                        results[name.replace('_in', '_out') + '_acc'] = acc
                results['teacher_bn_fingerprint_ok'] = (algorithm.check_teacher() == algorithm.teacher_fingerprint) if algorithm.tmodel is not None else None
                results['mem_gb'] = torch.cuda.max_memory_allocated() / (1024. ** 3) if device == "cuda" else 0.0
                results_keys = sorted(results.keys())
                if results_keys != last_results_keys:
                    misc.print_row(results_keys, colwidth=12)
                    last_results_keys = results_keys
                misc.print_row([results[key] for key in results_keys], colwidth=12)
                results.update({'hparams': hparams, 'args': vars(args), 'code_commit': prov.get("code_commit")})
                with open(results_path, 'a') as f:
                    f.write(json.dumps(to_python_type(results), sort_keys=True) + "\n")
                checkpoint_vals = collections.defaultdict(list)
                if np.isnan(results["loss"]):
                    nan_flag = True
                    print("NaN detected, terminating training")
                    break
            if step >= stop_steps or nan_flag:
                break
        if step >= stop_steps or nan_flag:
            break
        algorithm.update_scheduler()      # once per epoch

    if algorithm.tmodel is not None:
        algorithm.check_teacher()
        prov["teacher_test_acc_end"] = teachers.teacher_accuracy(algorithm.tmodel, eval_loaders[1], device, hparams)
        print(f"teacher test accuracy at the end: {prov['teacher_test_acc_end']:.4f}", flush=True)
    prov.update(finished=time.ctime(), diverged=nan_flag, last_step=step)
    write_provenance()
    if args.save_final_model:
        torch.save(algorithm.network.state_dict(), os.path.join(args.output_dir, 'model.pt'))
    with open(os.path.join(args.output_dir, 'done'), 'w') as f:
        f.write('done')


if __name__ == "__main__":
    main()
