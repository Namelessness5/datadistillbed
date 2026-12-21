"""Test grid launchers and collectors with synthetic runs and JSON references.

Check run identity, reference merging, stage matching and configuration selection.
"""
import json
import os
import random
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
RELEASE = os.path.dirname(HERE)
CNX = os.path.join(RELEASE, 'case_studies', 'ConvNextRoadmap'); EFF = os.path.join(RELEASE, 'case_studies', 'eff')
sys.path.insert(0, CNX); sys.path.insert(0, EFF)
from run_roadmap import STAGES  # noqa: E402

SERIES = ['CVDD', 'GVBSM', 'SCDD', 'SRe2L', 'WMDD']


def run(cmd, cwd):
    return subprocess.run([sys.executable] + cmd, cwd=cwd, capture_output=True, text=True)


def check_local_runs(tmp):
    """Both case studies can compare local results without any archive."""
    for cwd, script, stages, model_key, acc_key in [
        (CNX, 'collect_roadmap.py', STAGES, 'model', 'final_test_acc1'),
        (EFF, 'collect_scaling.py', [f'C{i}' for i in range(1, 9)], 'config', 'final_acc'),
    ]:
        root = os.path.join(tmp, 'local', script[:-3])
        for series, protocol, sign in [('full', 'hard', 1), ('CVDD', 'kd', -1)]:
            for i, stage in enumerate(stages):
                directory = os.path.join(root, series, protocol, stage)
                os.makedirs(directory)
                with open(os.path.join(directory, 'final.json'), 'w') as f:
                    json.dump({model_key: stage, acc_key: 50 + sign * i, 'label_protocol': protocol}, f)
        output = os.path.join(root, 'summary.json')
        proc = run([script, '--runs', root, '--out', output], cwd)
        assert proc.returncode == 0, proc.stderr
        with open(output) as f:
            summary = json.load(f)
        kd = summary['series']['CVDD/kd']
        assert summary['archived'] == [] and kd['n_new_runs'] == len(stages)
        assert abs(kd['rho'] + 1) < 1e-10
    print('  ok: both collectors rank local runs without a reference archive')


def main():
    rng = random.Random(1)
    tmp = tempfile.mkdtemp(prefix='dd_cs_tools_')
    check_local_runs(tmp)
    runs = os.path.join(tmp, 'convnext')
    # Vary micro-batch sizes while preserving the effective batch.
    for s in SERIES:
        for i, st in enumerate(STAGES):
            d = os.path.join(runs, s, 'hard', st); os.makedirs(d)
            cls = {'resnet50_baseline': 'ResNet', 'convnext_roadmap_k7': 'ConvNeXtRoadmap'}.get(st, 'RoadmapResNet' if i < 5 else 'ConvNeXtRoadmapMicro')
            json.dump(dict(model=st, model_class=cls, label_protocol='hard', final_epoch=299, final_test_acc1=5 + i + rng.random(), n_parameters=28589128,
                           micro_batch=512 if st == 'convnext_inverted' else 256, update_freq=8 if st == 'convnext_inverted' else 16, seed=0, epochs=300),
                      open(os.path.join(d, 'final.json'), 'w'))
    # Pair the WMDD endpoint with the official ConvNeXt-T class.
    ref = {'full/hard': {st: dict(acc=76 + i, status='completed', model_class='x', source_path=f'archive/origin/{st}', sha256=f'sha{i}') for i, st in enumerate(STAGES)}}
    for s in SERIES:
        ref[f'{s}/kd'] = {st: dict(acc=50 + i + rng.random(), status='completed', model_class='ConvNeXtRoadmapMicro' if i >= 6 else 'RoadmapResNet',
                                   source_path=f'archive/{s}/{st}', sha256=f'sha_{s}_{i}') for i, st in enumerate(STAGES)}
    ref['WMDD/kd']['convnext_tiny_official'] = ref['WMDD/kd'].pop('convnext_micro_ln'); ref['WMDD/kd']['convnext_tiny_official']['model_class'] = 'ConvNeXt'
    ref['full/hard']['convnext_tiny_official'] = dict(acc=87.0, status='completed', model_class='ConvNeXt', source_path='archive/origin/convnext_tiny', sha256='sha_t')
    ref['CVDD/hard_archived'] = {st: dict(acc=10 + i, status='completed', model_class=None, source_path=f'archive/CVDD_nkd/{st}', sha256=f'n{i}') for i, st in enumerate(STAGES)}
    rp = os.path.join(tmp, 'reference.json'); json.dump(dict(series=ref), open(rp, 'w'))
    out = os.path.join(tmp, 'collected.json')
    r = run(['collect_roadmap.py', '--runs', runs, '--reference', rp, '--out', out, '--epochs', '300'], CNX)
    assert r.returncode == 0, r.stderr[-1500:]
    d = json.load(open(out))
    assert sorted(d['series']) == sorted([f'{s}/hard' for s in SERIES] + [f'{s}/kd' for s in SERIES]), sorted(d['series'])
    assert d['origin'] == [76 + i for i in range(11)] and len([x for x in d['archived'] if x['series'] == 'full']) == 12   # eleven stages and the official endpoint
    assert all(d['series'][f'{s}/hard']['n_new_runs'] == 11 and d['series'][f'{s}/kd']['n_new_runs'] == 0 for s in SERIES)
    assert d['series']['WMDD/kd']['acc'][-1] is None and 'convnext_tiny_official' in d['series']['WMDD/kd']['extra'], "the official endpoint must be stored separately"
    assert d['series']['CVDD/hard']['rho'] > 0.99 and d['series']['CVDD/kd']['rho'] > 0.99
    assert d['hard_archived']['CVDD']['resnet50_baseline'] == 10
    # three correlations per series: the ten stages before LN, the common roadmap (micro-LN endpoint), the official endpoint
    w = d['series']['WMDD/kd']
    assert w['rho'] is None and w['n_stages_before_ln'] == 10 and w['rho_before_ln'] > 0.99, w
    assert w['n_stages_official'] == 11 and w['rho_official_endpoint'] is not None, "official endpoints must pair by model name"
    c = d['series']['CVDD/kd']; assert c['n_stages'] == 11 and c['rho_official_endpoint'] is None and c['rho_before_ln'] > 0.99, c
    # Change only the official endpoint and verify its effect on the correlation.
    ref['WMDD/kd']['convnext_tiny_official']['acc'] = 32.7; json.dump(dict(series=ref), open(rp, 'w'))
    r = run(['collect_roadmap.py', '--runs', runs, '--reference', rp, '--out', out, '--epochs', '300'], CNX); assert r.returncode == 0, r.stderr[-1500:]
    w = json.load(open(out))['series']['WMDD/kd']; assert w['rho_before_ln'] > 0.99 and w['rho_official_endpoint'] < w['rho_before_ln'] - 0.3, w
    print('  ok: roadmap references pair by model name with separate endpoint correlations')
    # a mismatching final.json is rejected by the collector and by the launcher
    bad = os.path.join(runs, 'CVDD', 'hard', 'convnext_micro_ln', 'final.json'); dd = json.load(open(bad)); dd['label_protocol'] = 'kd'; json.dump(dd, open(bad, 'w'))
    r = run(['collect_roadmap.py', '--runs', runs, '--reference', rp, '--out', out], CNX); assert r.returncode != 0 and 'label_protocol' in r.stderr
    dd['label_protocol'] = 'hard'; dd['epochs'] = 1; dd['final_epoch'] = 0; json.dump(dd, open(bad, 'w'))
    r = run(['run_roadmap.py', '--series', 'CVDD', '--protocol', 'hard', '--data_path', '/d', '--eval_data_path', '/v', '--out_dir', runs, '--stages', 'convnext_micro_ln',
             '--micro_batch', '256', '--skip_done'], CNX)
    assert r.returncode != 0 and 'different run' in (r.stdout + r.stderr), r.stdout + r.stderr
    dd['epochs'] = 300; dd['final_epoch'] = 299; json.dump(dd, open(bad, 'w'))
    r = run(['run_roadmap.py', '--series', 'CVDD', '--protocol', 'hard', '--data_path', '/d', '--eval_data_path', '/v', '--out_dir', runs, '--stages', 'convnext_micro_ln',
             '--micro_batch', '256', '--skip_done'], CNX)
    assert r.returncode == 0 and r.stdout.startswith('done:'), r.stdout + r.stderr
    r = run(['run_roadmap.py', '--series', 'CVDD', '--protocol', 'hard', '--data_path', '/d', '--eval_data_path', '/v', '--out_dir', runs, '--stages', 'convnext_micro_ln',
             '--micro_batch', '256', '--seed', '1', '--skip_done'], CNX)
    assert r.returncode != 0 and 'seed' in (r.stdout + r.stderr), "another seed must not reuse the run"
    print('  ok: run_roadmap --skip_done accepts only the planned run (epochs, seed, micro-batch) and stops on another run\'s file')
    r = run(['run_roadmap.py', '--series', 'WMDD', '--protocol', 'hard', '--data_path', '/d.tar', '--eval_data_path', '/v.tar', '--out_dir', runs, '--stages', 'resnet50_baseline',
             '--extra_stages', 'convnext_tiny_official', '--run_prefix', 'bash stage_and_run.sh'], CNX)
    lines = r.stdout.strip().splitlines(); assert r.returncode == 0 and len(lines) == 2 and all(l.startswith('bash stage_and_run.sh ') for l in lines), r.stdout + r.stderr
    assert '--model convnext_tiny_official' in lines[1] and '--save_ckpt false' in lines[1] and '/d.tar' in lines[1], lines[1]
    print('  ok: run_roadmap submits the extra official endpoint, keeps no checkpoints, and prepends the staging command')

    # Merge local EfficientNet runs with a KD reference.
    eruns = os.path.join(tmp, 'eff'); configs = [f'C{i}' for i in range(1, 9)]
    for s in SERIES:
        for i, c in enumerate(configs):
            d = os.path.join(eruns, s, 'hard', c); os.makedirs(d)
            json.dump(dict(config=c, label_protocol='hard', final_acc=20 + (8 - abs(i - 1)) * 0.3 + rng.random() * 0.1, best_acc=0, n_params=9.7e6, flops=1.5e9, seed=0, epochs=300,
                           batch_size=128, grad_accum=8), open(os.path.join(d, 'final.json'), 'w'))
    # Synthetic scores with a known winner and different margins for each series.
    archive = dict(
        full=[70, 80, 60, 50, 40, 30, 20, 10],
        methods={
            'CVDD':   [7,  8, 6, 5, 4, 3, 2, 1],
            'G-VBSM': [6,  9, 7, 5, 4, 3, 2, 1],
            'SCDD':   [5, 10, 6, 7, 4, 3, 2, 1],
            'SRe2L':  [4, 11, 5, 6, 7, 3, 2, 1],
            'WMDD':   [1, 12, 2, 3, 4, 5, 6, 7],
        },
    )
    apth = os.path.join(tmp, 'eff_archive.json'); json.dump(archive, open(apth, 'w'))
    eout = os.path.join(tmp, 'eff_collected.json')
    r = run(['collect_scaling.py', '--runs', eruns, '--archive', apth, '--out', eout, '--epochs', '300'], EFF); assert r.returncode == 0, r.stderr[-1500:]
    e = json.load(open(eout))
    assert sorted(e['series']) == sorted([f'{s}/hard' for s in SERIES] + [f'{s}/kd' for s in SERIES]) and 'GVBSM/kd' in e['series']
    assert e['full'] == archive['full'] and e['full_selected'] == 'C2' and all(e['series'][f'{s}/kd']['selected'] == 'C2' for s in SERIES)
    assert e['full_margin'] == 10
    for source, scores in archive['methods'].items():
        series = 'GVBSM' if source == 'G-VBSM' else source
        kd = e['series'][f'{series}/kd']
        assert kd['acc'] == scores and kd['n_new_runs'] == 0
        assert kd['margin'] == scores[1] - 7
    assert abs(e['series']['CVDD/kd']['rho'] - 1) < 1e-10
    assert e['series']['WMDD/kd']['rho'] < 0
    assert all(e['series'][f'{s}/hard']['n_new_runs'] == 8 for s in SERIES) and len(e['archived']) == 48
    r = run(['run_scaling_grid.py', '--series', 'CVDD', '--protocol', 'hard', '--data_path', '/d', '--val_path', '/v', '--out_dir', eruns, '--configs', 'C1', '--epochs', '1', '--skip_done'], EFF)
    assert r.returncode != 0 and 'different run' in (r.stdout + r.stderr)
    r = run(['run_scaling_grid.py', '--series', 'CVDD', '--protocol', 'hard', '--data_path', '/d', '--val_path', '/v', '--out_dir', eruns, '--configs', 'C1', '--skip_done'], EFF)
    assert r.returncode == 0 and r.stdout.startswith('done:'), r.stdout + r.stderr
    r = run(['run_scaling_grid.py', '--series', 'CVDD', '--protocol', 'hard', '--data_path', '/d', '--val_path', '/v', '--out_dir', eruns, '--configs', 'C1', '--batch_size', '64',
             '--grad_accum', '16', '--skip_done'], EFF)
    assert r.returncode != 0 and 'batch_size' in (r.stdout + r.stderr), "another micro-batch must not reuse the run"
    print('  ok: scaling references merge by name and --skip_done validates run settings')
    print('OK')


if __name__ == '__main__':
    main()
