"""Compare EfficientNet scaling configurations by final accuracy.

Read <runs>/<series>/<protocol>/<config>/final.json. Report Spearman correlation
with full/hard and the top configuration and margin for each series. Optional
archive values fill missing configurations and are listed in the output.
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
try:
    from domainbed.analysis.metrics import spearman
except ImportError:
    from scipy.stats import spearmanr
    def spearman(a, b):
        return float(spearmanr(a, b)[0])

CONFIGS = ['C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8']


ALIAS = {'G-VBSM': 'GVBSM', 'SRe$^2$L': 'SRe2L', 'origin': 'full'}


def read(runs, epochs=None):
    """{(series, protocol): {config: point}} from <runs>/<series>/<protocol>/<config>/final.json; a final.json whose recorded
    protocol, configuration or epochs disagree with its place is rejected (it belongs to another run)."""
    out = {}
    for f in glob.glob(os.path.join(runs, '*', '*', '*', 'final.json')):
        series, protocol, config = f.split(os.sep)[-4:-1]
        d = json.load(open(f))
        problems = []
        if d.get('label_protocol') not in (None, protocol): problems.append(f"label_protocol {d.get('label_protocol')} under {protocol}")
        if d.get('config') not in (None, config): problems.append(f"config {d.get('config')} under {config}")
        if epochs and d.get('epochs') != epochs: problems.append(f"epochs {d.get('epochs')}, expected {epochs}")
        if d.get('final_acc') is None: problems.append('no final accuracy')
        if problems:
            raise SystemExit(f"{f}: {'; '.join(problems)}")
        out.setdefault((series, protocol), {})[config] = dict(acc=d.get('final_acc'), best=d.get('best_acc'), n_params=d.get('n_params'), flops=d.get('flops'),
                                                             seed=d.get('seed'), epochs=d.get('epochs'), source=f)
    return out


def archived_series(archive):
    """Map reference accuracies to full-data and KD run keys."""
    out = {}
    if archive.get('full'):
        out[('full', 'hard')] = {c: dict(acc=v, source='archive:full') for c, v in zip(CONFIGS, archive['full']) if v is not None}
    for m, vals in (archive.get('methods') or {}).items():
        out[(ALIAS.get(m, m), 'kd')] = {c: dict(acc=v, source=f'archive:{m}') for c, v in zip(CONFIGS, vals) if v is not None}
    return out


def selection(acc):
    pairs = sorted([(v, c) for c, v in zip(CONFIGS, acc) if v is not None], reverse=True)
    if len(pairs) < 2:
        return None, None
    return pairs[0][1], round(pairs[0][0] - pairs[1][0], 3)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--runs', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--archive', default=None, help="JSON file with full and methods arrays for missing configurations")
    ap.add_argument('--epochs', type=int, default=None, help='reject new runs that did not train this many epochs')
    a = ap.parse_args()
    R = read(a.runs, a.epochs); archive = json.load(open(a.archive)) if a.archive else None
    A = archived_series(archive) if archive else {}
    archived = []
    # Local runs take precedence over archive values.
    keys = sorted(set(R) | set(A))
    merged = {}
    for key in keys:
        pts = {}
        for c in CONFIGS:
            if c in R.get(key, {}):
                pts[c] = R[key][c]
            elif c in A.get(key, {}):
                pts[c] = A[key][c]; archived.append(dict(series=key[0], protocol=key[1], config=c, source=A[key][c]['source']))
        merged[key] = pts
    full = [merged.get(('full', 'hard'), {}).get(c, {}).get('acc') for c in CONFIGS]
    sel, margin = selection(full)
    result = dict(configs=CONFIGS, full=full, full_selected=sel, full_margin=margin, series={}, archived=archived)
    for (series, protocol), pts in sorted(merged.items()):
        if series == 'full':
            continue
        acc = [pts.get(c, {}).get('acc') for c in CONFIGS]
        both = [(f, d) for f, d in zip(full, acc) if f is not None and d is not None]
        rho = spearman([f for f, _ in both], [d for _, d in both]) if len(both) >= 3 else None
        sel, margin = selection(acc)
        n_new = sum(1 for c in CONFIGS if c in R.get((series, protocol), {}))
        result['series'][f'{series}/{protocol}'] = dict(acc=acc, n_configs=len(both), n_new_runs=n_new, rho=rho, selected=sel, margin=margin, runs=pts)
        print(f'{series}/{protocol}: {len(both)} configurations ({n_new} new runs), rho {rho if rho is None else round(rho, 3)}, selects {sel} by {margin} points')
    json.dump(result, open(a.out, 'w'), indent=1)
    print('wrote', a.out)
