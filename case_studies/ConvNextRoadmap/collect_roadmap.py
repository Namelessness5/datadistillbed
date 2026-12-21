"""Compare distilled and full-data accuracy rankings by ConvNeXt stage.

Read <runs>/<series>/<protocol>/<stage>/final.json and use full/hard as the
baseline. Optional --reference data fills missing stages. The output records
the source of each reference value and flags model class mismatches.
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from run_roadmap import STAGES, EXTRA_STAGES  # noqa: E402

try:
    from domainbed.analysis.metrics import spearman
except ImportError:
    from scipy.stats import spearmanr
    def spearman(a, b):
        return float(spearmanr(a, b)[0])

ALIAS = {'G-VBSM': 'GVBSM', 'SRe$^2$L': 'SRe2L', 'origin': 'full'}


def read(runs, epochs=None):
    out = {}
    for f in glob.glob(os.path.join(runs, '*', '*', '*', 'final.json')):
        series, protocol, stage = f.split(os.sep)[-4:-1]
        series = ALIAS.get(series, series)
        d = json.load(open(f))
        problems = []
        if d.get('model') not in (None, stage): problems.append(f"model {d.get('model')} under {stage}")
        if d.get('label_protocol') not in (None, protocol): problems.append(f"label_protocol {d.get('label_protocol')} under {protocol}")
        if epochs and d.get('epochs') != epochs: problems.append(f"epochs {d.get('epochs')}, expected {epochs}")
        if d.get('final_test_acc1') is None: problems.append('no final accuracy')
        if problems:
            raise SystemExit(f"{f}: {'; '.join(problems)}")
        out.setdefault((series, protocol), {})[stage] = dict(acc=d['final_test_acc1'], epoch=d.get('final_epoch'), model_class=d.get('model_class'),
                                                             params=d.get('n_parameters'), micro_batch=d.get('micro_batch'), update_freq=d.get('update_freq'),
                                                             seed=d.get('seed'), source=f, origin='new')
    return out


def read_reference(path):
    ref = json.load(open(path))['series'] if path else {}
    out = {}
    for key, pts in ref.items():
        series, protocol = key.split('/'); series = ALIAS.get(series, series)
        out[(series, protocol)] = {st: dict(acc=p['acc'], model_class=p.get('model_class'), params=p.get('n_parameters'), status=p.get('status'),
                                          source=p.get('source_path'), sha256=p.get('sha256'), note=p.get('note'), origin='archive')
                                   for st, p in pts.items() if p.get('status') == 'completed' and p.get('acc') is not None}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--runs', required=True); ap.add_argument('--reference', default=None)
    ap.add_argument('--out', required=True); ap.add_argument('--epochs', type=int, default=None)
    a = ap.parse_args()
    R, A = read(a.runs, a.epochs), read_reference(a.reference)
    keys = sorted(set(R) | set(k for k in A if k[1] != 'hard_archived'))
    merged, archived, flags = {}, [], []
    for key in keys:
        pts = {}
        for st in STAGES + EXTRA_STAGES:
            if st in R.get(key, {}):
                pts[st] = R[key][st]
                ref_pt = A.get(key, {}).get(st)
                if ref_pt and ref_pt.get('model_class') and pts[st].get('model_class') and ref_pt['model_class'] != pts[st]['model_class']:
                    flags.append(dict(series=key[0], protocol=key[1], stage=st, new_class=pts[st]['model_class'], archived_class=ref_pt['model_class']))
            elif st in A.get(key, {}):
                pts[st] = A[key][st]; archived.append(dict(series=key[0], protocol=key[1], stage=st, source=pts[st]['source'], sha256=pts[st].get('sha256')))
        merged[key] = pts
    full = merged.get(('full', 'hard'), {})
    result = dict(stages=STAGES, extra_stages=EXTRA_STAGES, origin=[full.get(st, {}).get('acc') for st in STAGES],
                  origin_extra={st: full.get(st, {}).get('acc') for st in EXTRA_STAGES if st in full},
                  series={}, archived=archived, class_mismatches=flags,
                  hard_archived={k[0]: {st: p['acc'] for st, p in v.items()} for k, v in A.items() if k[1] == 'hard_archived'})
    for (series, protocol), pts in sorted(merged.items()):
        if series == 'full':
            continue
        acc = [pts.get(st, {}).get('acc') for st in STAGES]

        def rho_over(stages):
            both = [(full[st]['acc'], pts[st]['acc']) for st in stages if st in full and st in pts]
            return (spearman([f for f, _ in both], [d for _, d in both]) if len(both) >= 3 else None), len(both)
        # Report pre-LN stages and each matched LN endpoint separately.
        rho_bn, n_bn = rho_over(STAGES[:-1])
        rho_common, n_common = (rho_over(STAGES) if STAGES[-1] in pts and STAGES[-1] in full else (None, n_bn))
        rho_official, n_official = (rho_over(STAGES[:-1] + ['convnext_tiny_official'])
                                    if 'convnext_tiny_official' in pts and 'convnext_tiny_official' in full else (None, n_bn))
        extra = {st: pts[st]['acc'] for st in EXTRA_STAGES if st in pts}
        n_new = sum(1 for st in pts if pts[st].get('origin') == 'new')
        result['series'][f'{series}/{protocol}'] = dict(acc=acc, extra=extra, n_new_runs=n_new, n_stages_before_ln=n_bn,
                                                        rho_before_ln=rho_bn, rho=rho_common, n_stages=n_common,
                                                        rho_official_endpoint=rho_official, n_stages_official=n_official,
                                                        classes={st: pts[st].get('model_class') for st in pts}, runs=pts)
        fmt = lambda r: 'n/a' if r is None else f'{r:.3f}'
        print(f'{series}/{protocol}: {n_new} new runs; rho over the ten stages before LN {fmt(rho_bn)} ({n_bn}); with the common '
              f'micro-LN endpoint {fmt(rho_common)}; with the official ConvNeXt-T endpoint {fmt(rho_official)}'
              + (f'; extra endpoints {extra}' if extra else ''))
    for fl in flags:
        print('class differs from the archived point:', fl)
    json.dump(result, open(a.out, 'w'), indent=1)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
