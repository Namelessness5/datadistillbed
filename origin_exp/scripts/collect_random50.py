"""Collect every Random-50 outcome and compare fixed subsets to origin."""
import argparse
import collections
import csv
import datetime
import json
import math
from pathlib import Path
import statistics

from audit_actual_hparams import matches, META
from compare_to_reference import CELLS, load_ref, load_new, spearman, ndcg, topk_overlap, mrr
from origin_jobs import BASE, atomic_json, records
from random50_jobs import output_path, result_state


def write_csv(path, rows, fields=None):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def expected_reference_value(field, ref, epochs):
    # The CSV contains the scheduler-resolved warmup at 100 epochs.
    # Keep its sampled ratio and derive the value for this run's horizon.
    if field == 'lr_warmup_epochs' and ref.get('use_warm_up') == 'True':
        return str(max(1, float(ref['warm_up_ratio']) * epochs))
    return ref[field]


def metrics(keys, ref, new, threshold):
    keys = sorted(keys)
    if not keys:
        return dict(paired=0)
    x, y = [ref[k] for k in keys], [new[k] for k in keys]
    filt = [k for k in keys if ref[k] > threshold and new[k] > threshold]
    return dict(paired=len(keys), rho=spearman(x, y),
                rho_filt=spearman([ref[k] for k in filt], [new[k] for k in filt]), filtered_pairs=len(filt),
                ndcg10=ndcg(keys, ref, new), overlap10=topk_overlap(keys, ref, new), mrr10=mrr(keys, ref, new),
                max_ref_paired=max(x), max_random_paired=max(y), mae=statistics.mean(abs(a-b) for a,b in zip(x,y)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--require-finished', action='store_true')
    args = ap.parse_args()
    root = args.root
    manifest = json.loads((root / 'metadata/manifest.json').read_text())
    horizons = {spec.get('epochs', 100) for spec in manifest}
    assert len(horizons) == 1, horizons
    epochs = horizons.pop()
    refs = {}
    for label, cell, filename, thr in CELLS:
        refs[cell] = {(int(r['hparams_seed']), int(r['trial_seed'])): r for r in
                      csv.DictReader(open(BASE / 'reference' / filename))}
    outcomes, differences, detail = [], [], []
    new_by_cell = collections.defaultdict(lambda: collections.defaultdict(dict))
    counts = collections.Counter()
    field_checks = 0
    for spec in manifest:
        out = output_path(root, spec)
        state = result_state(out, spec.get('epochs', 100))
        recs = records(out)
        last = recs[-1] if recs else {}
        execution = json.loads((out / 'execution.json').read_text()) if (out / 'execution.json').exists() else {}
        if execution and execution.get('returncode') != 0:
            state = 'runtime_error'
        elif not execution:
            state = 'not_finished'
        key = (spec['hparams_seed'], spec['trial_seed'])
        ref = refs[spec['cell']].get(key)
        row = dict(subset_seed=spec['subset_seed'], cell=spec['cell'], hparams_seed=key[0], trial_seed=key[1],
                   seed=spec['seed'], state=state, epoch=last.get('epoch'), checkpoints=len(recs),
                   accuracy=last.get('env1_in_acc'), loss=last.get('loss'),
                   ref_complete=ref.get('complete') if ref else None, ref_acc=ref.get('ref_acc') if ref else None,
                   batch_size=spec['batch_size'], actual_batch_size=last.get('hparams', {}).get('batch_size'),
                   subset_sha256=spec['subset_sha256'], path=str(out))
        outcomes.append(row)
        counts[state] += 1
        if last:
            hp = last['hparams']
            if ref:
                for field in set(ref) - META:
                    field_checks += 1
                    expected = expected_reference_value(field, ref, epochs)
                    if not matches(hp.get(field), expected):
                        differences.append(dict(subset_seed=spec['subset_seed'], cell=spec['cell'], key=spec['key'],
                                                field=field, expected=expected, actual=hp.get(field)))
            for field in ['hparams_seed', 'trial_seed', 'seed', 'dataset']:
                if last['args'].get(field) != spec[field]:
                    differences.append(dict(subset_seed=spec['subset_seed'], cell=spec['cell'], key=spec['key'],
                                            field='args.' + field, expected=spec[field], actual=last['args'].get(field)))
            assert hp['batch_size'] == spec['batch_size'], (spec, hp['batch_size'])
            for section in ['args', 'hparams']:
                if last[section].get('epochs') != epochs:
                    differences.append(dict(subset_seed=spec['subset_seed'], cell=spec['cell'], key=spec['key'],
                                            field=section+'.epochs', expected=epochs, actual=last[section].get('epochs')))
        if state == 'complete':
            new_by_cell[spec['cell']][spec['subset_seed']][key] = last['env1_in_acc']
            if ref and ref['complete'] == '1':
                detail.append(dict(subset_seed=spec['subset_seed'], cell=spec['cell'], hparams_seed=key[0], trial_seed=key[1],
                                   ref_acc=float(ref['ref_acc']), random_acc=last['env1_in_acc'],
                                   delta=last['env1_in_acc']-float(ref['ref_acc'])))
    rows = []
    for label, cell, filename, thr in CELLS:
        ref, _ = load_ref(BASE / 'reference' / filename)
        new = [new_by_cell[cell][ss] for ss in range(3)]
        common = set(ref).intersection(*(set(n) for n in new))
        for ss in range(3):
            subcounts = collections.Counter(r['state'] for r in outcomes if r['cell'] == cell and r['subset_seed'] == ss)
            for mode, keys in [('paired', set(ref) & set(new[ss])), ('common_three_subsets', common)]:
                rows.append(dict(cell=cell, subset_seed=ss, comparison=mode, completed=subcounts['complete'],
                                 nan=subcounts['nan'], **metrics(keys, ref, new[ss], thr)))
    averages = []
    metric_names = ['rho', 'rho_filt', 'ndcg10', 'overlap10', 'mrr10', 'max_random_paired', 'mae']
    for _, cell, _, _ in CELLS:
        for mode in ['paired', 'common_three_subsets']:
            selected = [r for r in rows if r['cell'] == cell and r['comparison'] == mode]
            item = dict(cell=cell, comparison=mode)
            for name in metric_names:
                vals = [r[name] for r in selected if name in r and math.isfinite(r[name])]
                item[name+'_mean'] = statistics.mean(vals) if vals else None
                item[name+'_std'] = statistics.stdev(vals) if len(vals) > 1 else None
            averages.append(item)
    done = all(r['state'] in ('complete', 'nan') for r in outcomes)
    summary = dict(timestamp=datetime.datetime.now().astimezone().isoformat(), status='finished' if done else 'incomplete',
                   expected_runs=3600, epochs=epochs, counts=dict(counts), paired_rows=len(detail), reference_hparam_checks=field_checks,
                   hparam_mismatches=len(differences), per_subset=rows, aggregate=averages,
                   standard_deviation='sample standard deviation across three independently sampled datasets',
                   reference='shared reference CSVs for all subsets',
                   metric_implementation='compute pairwise metrics on completed runs using compare_to_reference.py')
    atomic_json(root / 'summary.json', summary)
    write_csv(root / 'runs.csv', outcomes)
    write_csv(root / 'early_terminations.csv', [r for r in outcomes if r['state'] == 'nan'], list(outcomes[0]))
    write_csv(root / 'delta.csv', detail, ['subset_seed','cell','hparams_seed','trial_seed','ref_acc','random_acc','delta'])
    write_csv(root / 'metrics.csv', rows, ['cell','subset_seed','comparison','completed','nan','paired','rho','rho_filt',
                                         'filtered_pairs','ndcg10','overlap10','mrr10','max_ref_paired','max_random_paired','mae'])
    write_csv(root / 'aggregate.csv', averages)
    atomic_json(root / 'metadata/final_hparam_differences.json', differences)
    lines = [f'Random-50 每个子集每类抽取 50 张图像，训练 {epochs} 轮。',
             '仅对已完成且准确率为有限值的结果进行排序比较。',
             f"状态: {summary['status']}; 总计3600; {dict(counts)}", '',
             'cell                 subset complete NaN paired     rho rho_filt NDCG@10 Ov@10 MRR@10']
    for r in rows:
        if r['comparison'] == 'paired' and r['paired']:
            lines.append(f"{r['cell']:22s} {r['subset_seed']:1d} {r['completed']:6d} {r['nan']:3d} {r['paired']:6d} "
                         f"{r['rho']:7.4f} {r['rho_filt']:8.4f} {r['ndcg10']:7.4f} {r['overlap10']:5.2f} {r['mrr10']:6.4f}")
    lines.extend(['', '三份子集各自配对指标的均值 ± 样本标准差:'])
    for r in averages:
        if r['comparison'] == 'paired' and r['rho_mean'] is not None:
            lines.append(f"{r['cell']:22s} rho={r['rho_mean']:.4f} ± {r['rho_std']:.4f}; "
                         f"NDCG@10={r['ndcg10_mean']:.4f} ± {r['ndcg10_std']:.4f}")
    lines.extend(['', 'metrics.csv / aggregate.csv 另含三份子集共同有效配置上的比较。',
                  f'最终记录超参核对: {field_checks} 项，差异 {len(differences)} 项。',
                  '不同子集之间允许样本重叠。'])
    (root / 'comparison.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
    if differences or (args.require_finished and not done):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
