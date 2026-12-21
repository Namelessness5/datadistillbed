"""Print or submit a training command for each selected ConvNeXt stage.

Use hard for folder labels or kd for a ResNet-18 teacher. Results go to
<out_dir>/<series>/<protocol>/<stage>/final.json. With --skip_done, existing
results must match the requested run.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys

STAGES = ['resnet50_baseline', 'resnet50_macro_ratio', 'resnet50_macro_stem', 'resnet50_resnextify', 'convnext_inverted',
          'convnext_roadmap_k7', 'convnext_phase5_large_kernel', 'convnext_micro_gelu', 'convnext_micro_fewer_acts',
          'convnext_micro_fewer_norms', 'convnext_micro_ln']
EXTRA_STAGES = ['convnext_tiny_official', 'convnext_micro_ln_postpool']
MICRO_BATCH = {'WMDD': (512, 8)}
DEFAULT_MICRO_BATCH = (1024, 4)
INVERTED_MICRO_BATCH = (512, 8)
EFFECTIVE_BATCH = 4096


def micro_batch(args, stage):
    bs, uf = MICRO_BATCH.get(args.series, DEFAULT_MICRO_BATCH)
    if stage == 'convnext_inverted':
        bs, uf = INVERTED_MICRO_BATCH
    if args.micro_batch:   # Adjust accumulation to keep the effective batch fixed.
        bs, uf = args.micro_batch, EFFECTIVE_BATCH // args.micro_batch
        assert bs * uf == EFFECTIVE_BATCH, "--micro_batch must divide 4096"
    return bs, uf


def command(args, stage):
    bs, uf = micro_batch(args, stage)
    out = os.path.join(args.out_dir, args.series, args.protocol, stage)
    cmd = [args.python, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'main.py'), '--model', stage, '--data_set', 'image_folder',
           '--data_path', args.data_path, '--eval_data_path', args.eval_data_path, '--nb_classes', '1000', '--output_dir', out,
           '--epochs', str(args.epochs), '--batch_size', str(bs), '--update_freq', str(uf), '--lr', '0.004', '--warmup_epochs', '20',
           '--drop_path', '0.4', '--use_amp', 'true', '--model_ema', 'true', '--model_ema_eval', 'true', '--model_ema_decay', '0.9999',
           '--seed', str(args.seed), '--eval_every', str(args.eval_every), '--num_workers', str(args.num_workers),
           '--kd', 'true' if args.protocol == 'kd' else 'false', '--kd_temperature', '20', '--kd_alpha', '1', '--auto_resume', 'false',
           '--save_ckpt', 'true' if args.save_ckpt else 'false']
    return cmd, out


def expected(args, stage):
    bs, uf = micro_batch(args, stage)
    return dict(model=stage, label_protocol=args.protocol, epochs=args.epochs, seed=args.seed, micro_batch=bs, update_freq=uf)


def completed(out, expect):
    """True if <out>/final.json records exactly the planned run; False if there is none; SystemExit on a different run."""
    f = os.path.join(out, 'final.json')
    if not os.path.exists(f):
        return False
    d = json.load(open(f))
    diff = {k: (d.get(k), v) for k, v in expect.items() if d.get(k) != v}
    if d.get('final_epoch') is None or int(d.get('final_epoch', -1)) != expect['epochs'] - 1:
        diff['final_epoch'] = (d.get('final_epoch'), expect['epochs'] - 1)
    if diff:
        raise SystemExit(f"{f} belongs to a different run (recorded vs planned): {diff}; use another --out_dir")
    return True


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--series', required=True, help='CVDD, GVBSM, SCDD, SRe2L, WMDD or full')
    ap.add_argument('--protocol', choices=['hard', 'kd'], required=True)
    ap.add_argument('--data_path', required=True); ap.add_argument('--eval_data_path', required=True); ap.add_argument('--out_dir', required=True)
    ap.add_argument('--stages', default='all', help='all, none, or a comma-separated subset of the eleven stages'); ap.add_argument('--extra_stages', default='', help='comma-separated extra stages, e.g. convnext_tiny_official')
    ap.add_argument('--epochs', type=int, default=300); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--eval_every', type=int, default=25); ap.add_argument('--num_workers', type=int, default=16)
    ap.add_argument('--micro_batch', type=int, default=None, help='override the micro-batch for all stages with a divisor of 4096')
    ap.add_argument('--python', default=os.environ.get('DD_CNX_PYTHON', sys.executable))
    ap.add_argument('--submit', default=None, help='command prefix that takes the training command as one shell line')
    ap.add_argument('--run_prefix', default='', help='prepended to the training command inside the job, e.g. "bash case_studies/slurm/stage_and_run.sh" (extracts tar inputs on node-local storage)')
    ap.add_argument('--save_ckpt', action='store_true', help='save model, EMA and optimizer checkpoints')
    ap.add_argument('--skip_done', action='store_true', help='skip stages whose final.json records exactly the planned run')
    a = ap.parse_args()
    if a.series == 'full' and a.protocol == 'kd':
        raise SystemExit('the full-data runs are hard-label runs')
    stages = ([] if a.stages in ('', 'none') else STAGES if a.stages == 'all' else a.stages.split(',')) + [x for x in a.extra_stages.split(',') if x]
    unknown = [x for x in stages if x not in STAGES + EXTRA_STAGES]
    if unknown:
        raise SystemExit(f'unknown stages {unknown}; known: {STAGES + EXTRA_STAGES}')
    for st in stages:
        cmd, out = command(a, st)
        if a.skip_done and completed(out, expected(a, st)):
            print('done:', out); continue
        line = ' '.join(shlex.quote(c) for c in cmd)
        if a.run_prefix:
            line = a.run_prefix.strip() + ' ' + line
        if a.submit:
            subprocess.run(a.submit.split() + [line], check=True)
        else:
            print(line)
