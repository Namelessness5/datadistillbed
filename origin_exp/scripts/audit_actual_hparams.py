"""Audit recorded training hparams against reference CSVs, without rounding.

Read a snapshot of every available results.jsonl and audit each checkpoint in
its last run segment. A missing optional warmup field matches an empty reference
only when warmup is disabled. CSV does not store the actual original training
seed; seeds/CLI settings are checked against the supplied sweep protocol.
"""
import argparse
import collections
import csv
import datetime
import hashlib
import json
import math
from pathlib import Path
import sys

CELLS = ['cifar10', 'cifar100', 'cifar10-resnet', 'cifar100-resnet']
META = {'hparams_seed', 'trial_seed', 'run_hash', 'ref_acc', 'final_epoch', 'complete', 'n_checkpoints'}


def matches(value, reference):
    if reference in ('', 'None'):
        return value is None
    if reference in ('True', 'False'):
        return type(value) is bool and value == (reference == 'True')
    try:
        number = float(reference)
    except ValueError:
        return isinstance(value, str) and value == reference
    return type(value) in (int, float) and value == number


def write_csv(path, fields, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, type=Path)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--require-all-runs', action='store_true', help='Fail if any manifest entry lacks actual records')
    args = ap.parse_args()
    root = args.root.resolve()
    timestamp = datetime.datetime.now().astimezone()
    output = args.output or root / 'metadata' / ('actual_hparams_audit_' + timestamp.strftime('%Y%m%d_%H%M%S'))
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root / 'metadata/manifest.json').read_text())
    expected_runs = {(r['cell'], r['key']): r for r in manifest}
    refs, fields, reference_hashes = {}, {}, {}
    for cell in CELLS:
        path = root / 'source/reference' / ('hparams_' + cell.replace('-', '_') + '.csv')
        reference_hashes[cell] = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open() as f:
            reader = csv.DictReader(f)
            fields[cell] = [name for name in reader.fieldnames if name not in META]
            refs[cell] = {(int(r['hparams_seed']), int(r['trial_seed'])): r for r in reader}
        assert len(fields[cell]) == 25

    per_run, differences, nan_fields, parse_issues, all_fields = [], [], [], [], []
    counts = collections.Counter()
    per_cell = collections.defaultdict(collections.Counter)
    for (cell, key), spec in expected_runs.items():
        out = root / 'results' / ('origin-dmb-' + cell) / key
        path = out / 'results.jsonl'
        ref = refs[cell].get((spec['hparams_seed'], spec['trial_seed']))
        base = dict(cell=cell, hparams_seed=spec['hparams_seed'], trial_seed=spec['trial_seed'])
        info = dict(base, status='no_actual_record_yet', checkpoints=0, epoch=None,
                    early_nan=False, mismatches=0, reference_complete=ref['complete'] if ref else None)
        if not path.exists():
            per_run.append(info)
            per_cell[cell]['no_actual_record_yet'] += 1
            continue
        content = path.read_text()
        recs = []
        lines = content.splitlines()
        for index, line in enumerate(lines):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                # The live writer may be midway through the final line.
                status = 'partial_live_tail' if index == len(lines)-1 and not content.endswith('\n') else 'invalid_json'
                parse_issues.append(dict(path=str(path), line=index+1, status=status))
                continue
            if recs and r.get('epoch', 0) < recs[-1].get('epoch', 0):
                recs = []
            recs.append(r)
        if not recs:
            per_run.append(info)
            per_cell[cell]['no_actual_record_yet'] += 1
            continue
        counts['runs_with_actual_records'] += 1
        per_cell[cell]['runs_with_actual_records'] += 1
        counts['checkpoints'] += len(recs)
        last = recs[-1]
        early_nan = last.get('epoch', 0) < 98.5 and math.isnan(last.get('loss', 0))
        info.update(checkpoints=len(recs), epoch=last.get('epoch'), early_nan=early_nan,
                    status='matched' if ref else 'no_reference_row')
        if early_nan:
            counts['early_nan_runs'] += 1
        if not ref:
            counts['runs_without_reference'] += 1
        else:
            counts['runs_compared_to_reference'] += 1
        expected_seed = int(hashlib.md5(str((spec['dataset'], 'ERM', [1], spec['hparams_seed'], spec['trial_seed'])).encode()).hexdigest(), 16) % (2**31)
        protocol = dict(dataset=spec['dataset'], algorithm='ERM', hparams_seed=spec['hparams_seed'],
                        trial_seed=spec['trial_seed'], seed=expected_seed, test_envs=[1],
                        epochs=100, n_steps=5000000000, checkpoint_freq=50,
                        train_test=True, task='domain_generalization', holdout_fraction=0.2,
                        uda_holdout_fraction=0)
        assert spec['seed'] == expected_seed
        bad_fields = set()
        for checkpoint, rec in enumerate(recs, 1):
            hp, actual_args = rec.get('hparams', {}), rec.get('args', {})
            if ref:
                for name in fields[cell]:
                    optional_absent = (name == 'lr_warmup_epochs' and ref[name] in ('', 'None')
                                       and ref['use_warm_up'] == 'False' and hp.get('use_warm_up') is False)
                    present = name in hp
                    ok = (present or optional_absent) and matches(hp.get(name), ref[name])
                    counts['checkpoint_field_comparisons'] += 1
                    if not present and optional_absent:
                        counts['optional_absent_warmup_comparisons'] += 1
                    if not ok:
                        bad_fields.add(name)
                        differences.append(dict(base, checkpoint=checkpoint, epoch=rec.get('epoch'),
                                                category='reference_hparam', field=name,
                                                reference=ref[name], actual=hp.get(name), present=present))
            for name, expected in protocol.items():
                counts['protocol_comparisons'] += 1
                actual = actual_args.get(name)
                if name not in actual_args or actual != expected or (type(expected) is bool and type(actual) is not bool):
                    bad_fields.add('args.' + name)
                    differences.append(dict(base, checkpoint=checkpoint, epoch=rec.get('epoch'),
                                            category='supplied_protocol', field='args.'+name,
                                            reference=expected, actual=actual, present=name in actual_args))
            for name, expected in [('epochs', 100), ('lr_scheme', 'old'), ('lr_log_multiplier', 0.0)]:
                counts['protocol_comparisons'] += 1
                if name not in hp or hp[name] != expected:
                    bad_fields.add(name)
                    differences.append(dict(base, checkpoint=checkpoint, epoch=rec.get('epoch'),
                                            category='supplied_protocol', field=name,
                                            reference=expected, actual=hp.get(name), present=name in hp))
        if ref:
            for name in fields[cell]:
                row = dict(base, field=name, reference=ref[name],
                           actual=json.dumps(last['hparams'].get(name), ensure_ascii=False),
                           actual_present=name in last['hparams'],
                           match_at_every_checkpoint=name not in bad_fields)
                all_fields.append(row)
                if early_nan:
                    nan_fields.append(row)
        info['mismatches'] = len(bad_fields)
        if bad_fields:
            info['status'] = 'mismatch'
            counts['mismatching_runs'] += 1
            per_cell[cell]['mismatching_runs'] += 1
        elif ref:
            per_cell[cell]['matched_runs'] += 1
        per_run.append(info)

    summary = dict(timestamp=timestamp.isoformat(), counts=dict(counts), per_cell=dict(per_cell),
                   mismatching_checkpoint_fields=len(differences), parse_issues=parse_issues,
                   actual_records_pending=sum(r['status']=='no_actual_record_yet' for r in per_run),
                   reference_rows=sum(map(len, refs.values())), reference_sha256=reference_hashes,
                   field_names=fields[CELLS[0]], float_comparison='exact equality after parsing CSV to binary64; no rounding, no tolerance',
                   optional_missing_field='lr_warmup_epochs only when warmup disabled and reference empty',
                   seed_check_scope='Against supplied sweep formula; original training seed is not exported in reference CSV.',
                   nonreference_fields_in_actual=sorted(set(last['hparams'])-set(fields[CELLS[0]])) if counts['runs_with_actual_records'] else [])
    (output/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False)+'\n')
    write_csv(output/'per_run.csv', list(per_run[0]), per_run)
    fieldnames = ['cell','hparams_seed','trial_seed','field','reference','actual','actual_present','match_at_every_checkpoint']
    write_csv(output/'per_field.csv', fieldnames, all_fields)
    write_csv(output/'early_nan_per_field.csv', fieldnames, nan_fields)
    write_csv(output/'differences.csv', ['cell','hparams_seed','trial_seed','checkpoint','epoch','category','field','reference','actual','present'], differences)
    print(json.dumps({k:summary[k] for k in ['timestamp','counts','per_cell','mismatching_checkpoint_fields','actual_records_pending','parse_issues']}, indent=2))
    print('Audit output:', output)
    if (differences or any(r['status']=='invalid_json' for r in parse_issues)
            or (args.require_all_runs and summary['actual_records_pending'])):
        sys.exit(1)


if __name__ == '__main__':
    main()
