"""Print or submit one EfficientNet training command per selected configuration.

Use hard for folder labels or kd for a ResNet-18 teacher. Results go to
<out_dir>/<series>/<protocol>/<config>/final.json. With --skip_done, existing
results must match the requested run.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys

CONFIGS = ['C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8']


def completed(run_dir, expect):
    """True if <run_dir>/final.json records exactly the planned run; False if there is none; SystemExit on a different run."""
    f = os.path.join(run_dir, 'final.json')
    if not os.path.exists(f):
        return False
    d = json.load(open(f))
    diff = {k: (d.get(k), v) for k, v in expect.items() if d.get(k) != v}
    if d.get('final_acc') is None:
        diff['final_acc'] = (None, 'a final accuracy')
    if diff:
        raise SystemExit(f"{f} belongs to a different run (recorded vs planned): {diff}; use another --out_dir")
    return True


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--series', required=True, help='CVDD, GVBSM, SCDD, SRe2L, WMDD or full'); ap.add_argument('--protocol', choices=['hard', 'kd'], required=True)
    ap.add_argument('--data_path', required=True); ap.add_argument('--val_path', required=True); ap.add_argument('--out_dir', required=True)
    ap.add_argument('--configs', default=','.join(CONFIGS)); ap.add_argument('--epochs', type=int, default=300); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--batch_size', type=int, default=128); ap.add_argument('--grad_accum', type=int, default=8); ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--teacher_path', default=''); ap.add_argument('--python', default=os.environ.get('DD_PYTHON', sys.executable)); ap.add_argument('--submit', default=None)
    ap.add_argument('--run_prefix', default='', help='prepended to the training command inside the job, e.g. "bash case_studies/slurm/stage_and_run.sh" (extracts tar inputs on node-local storage)')
    ap.add_argument('--skip_done', action='store_true')
    a = ap.parse_args()
    if a.series == 'full' and a.protocol == 'kd':
        raise SystemExit('the full-data runs are hard-label runs')
    for c in a.configs.split(','):
        out = os.path.join(a.out_dir, a.series, a.protocol)
        if a.skip_done and completed(os.path.join(out, c), dict(config=c, label_protocol=a.protocol, epochs=a.epochs, seed=a.seed,
                                                              batch_size=a.batch_size, grad_accum=a.grad_accum)):
            print('done:', os.path.join(out, c)); continue
        cmd = [a.python, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'train_scaling.py'), '--config', c, '--data_path', a.data_path,
               '--val_path', a.val_path, '--out_dir', out, '--epochs', str(a.epochs), '--batch_size', str(a.batch_size), '--grad_accum', str(a.grad_accum),
               '--workers', str(a.workers), '--seed', str(a.seed)]
        if a.protocol == 'kd':
            cmd += ['--kd'] + (['--teacher_path', a.teacher_path] if a.teacher_path else [])
        line = ' '.join(shlex.quote(x) for x in cmd)
        if a.run_prefix:
            line = a.run_prefix.strip() + ' ' + line
        if a.submit:
            subprocess.run(a.submit.split() + [line], check=True)
        else:
            print(line)
