import os
"""Compare Random-50 at the new and old epoch horizons and both origins on the same valid configuration keys."""
import argparse
import collections
import csv
import json
import math
from pathlib import Path
import statistics

from collect_random50 import metrics, write_csv
from compare_to_reference import CELLS, load_ref, load_new
from origin_jobs import BASE, atomic_json
from origin_jobs import records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    args = ap.parse_args()
    root = args.root
    local_origin = Path(os.environ.get('ORIGIN_ROOT', './outputs/origin'))
    random_root = Path(os.environ.get('RANDOM50_ROOT', './outputs/random50'))
    assert json.loads((root/'summary.json').read_text())['status'] == 'finished'
    rows, max_rows = [], []
    for _, cell, filename, threshold in CELLS:
        original, _ = load_ref(BASE/'reference'/filename)
        cluster, _, _ = load_new(local_origin/'results', cell)
        valid_cluster = set()
        for output in (local_origin/'results'/('origin-dmb-'+cell)).iterdir():
            recs = records(output) if output.is_dir() else []
            if (recs and recs[-1].get('epoch', 0) >= 100
                    and math.isfinite(recs[-1].get('loss', float('nan')))
                    and math.isfinite(recs[-1].get('env1_in_acc', float('nan')))):
                last = recs[-1]
                valid_cluster.add((last['args']['hparams_seed'], last['args']['trial_seed']))
        cluster = {k:v for k,v in cluster.items() if k in valid_cluster and math.isfinite(v)}
        collections_by_method = {}
        for method, method_root in [('Random-50-e300',root),('Random-50-e100',random_root)]:
            runs = list(csv.DictReader(open(method_root/'runs.csv')))
            collections_by_method[method] = [{(int(r['hparams_seed']),int(r['trial_seed'])):float(r['accuracy'])
                for r in runs if r['cell']==cell and int(r['subset_seed'])==ss and r['state']=='complete'} for ss in range(3)]
        all_sets = [original,cluster]+[d for sets in collections_by_method.values() for d in sets]
        common = set.intersection(*(set(d) for d in all_sets))
        for method, sets in list(collections_by_method.items())+[('Origin-cluster',[cluster]),('Origin-reference',[original])]:
            for ss, values in enumerate(sets):
                max_rows.append(dict(cell=cell,method=method,subset_seed=ss if len(sets)==3 else '',
                                     complete=len(values),max_accuracy=max(values.values()) if values else None))
        for ref_name, reference in [('original-reference',original),('cluster-origin',cluster)]:
            for method, sets in collections_by_method.items():
                for ss, values in enumerate(sets):
                    m = metrics(common,reference,values,threshold)
                    m['max_selected_paired']=m.pop('max_random_paired',None)
                    rows.append(dict(cell=cell,reference=ref_name,method=method,subset_seed=ss,**m))
    aggregate = []
    for key in sorted({(r['cell'],r['reference'],r['method']) for r in rows}):
        selected = [r for r in rows if (r['cell'],r['reference'],r['method'])==key]
        row = dict(zip(['cell','reference','method'],key))
        row['common_pairs'] = selected[0]['paired']
        for metric in ['rho','rho_filt','ndcg10','overlap10','mrr10','max_selected_paired','mae']:
            values=[r[metric] for r in selected if r.get(metric) is not None and math.isfinite(r[metric])]
            row[metric+'_mean']=statistics.mean(values) if values else None
            row[metric+'_std']=statistics.stdev(values) if len(values)>1 else None
        aggregate.append(row)
    write_csv(root/'baseline_common_metrics.csv',rows)
    write_csv(root/'baseline_common_aggregate.csv',aggregate)
    write_csv(root/'global_max_accuracy.csv',max_rows)
    atomic_json(root/'baseline_comparison.json',dict(common_key_rule='intersection of both origins and all six subset evaluations within each cell',
                reference=str(BASE/'reference'),cluster_origin=str(local_origin),random50=str(random_root),
                aggregate=aggregate,global_max_accuracy=max_rows))
    print(json.dumps(dict(comparisons=len(aggregate), global_max_accuracy=max_rows),indent=2),flush=True)


if __name__ == '__main__':
    main()
