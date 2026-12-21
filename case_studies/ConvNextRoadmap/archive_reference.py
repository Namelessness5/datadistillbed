"""Build a ConvNeXt roadmap reference from the base series in a Parquet file.

Match stages by model class and name. Keep fixed-order _nkd runs separate
under hard_archived and record the source path and checksum for each point.
"""
import argparse
import json
import re

import pyarrow.parquet as pq

STAGE_CLASS = {   # Model classes returned by roadmap.create_model
    'resnet50_baseline': 'ResNet', 'resnet50_macro_ratio': 'RoadmapResNet', 'resnet50_macro_stem': 'RoadmapResNet',
    'resnet50_resnextify': 'RoadmapResNet', 'convnext_inverted': 'RoadmapResNet', 'convnext_roadmap_k7': 'ConvNeXtRoadmap',
    'convnext_phase5_large_kernel': 'ConvNeXtRoadmapMicro', 'convnext_micro_gelu': 'ConvNeXtRoadmapMicro',
    'convnext_micro_fewer_acts': 'ConvNeXtRoadmapMicro', 'convnext_micro_fewer_norms': 'ConvNeXtRoadmapMicro',
    'convnext_micro_ln': 'ConvNeXtRoadmapMicro', 'convnext_roadmap_k7_micro': 'ConvNeXtRoadmap', 'convnext_tiny': 'ConvNeXtRoadmapMicro',
    'convnext_tiny_official': 'ConvNeXt', 'convnext_micro_ln_postpool': 'ConvNeXtRoadmapMicro',
}
# Map source aliases to the official ConvNeXt-T endpoint before pairing.
CLASS_EXCEPTIONS = {('WMDD', 'convnext_micro_ln'): ('convnext_tiny_official', 'ConvNeXt',
                    'Official ConvNeXt-T with final LayerNorm after pooling'),
                    ('full', 'convnext_tiny'): ('convnext_tiny_official', 'ConvNeXt',
                    'Official ConvNeXt-T with final LayerNorm after pooling')}
SERIES = {'CVDD': 'CVDD', 'GVBSM': 'GVBSM', 'SCDD': 'SCDD', 'SRe2L': 'SRe2L', 'WMDD': 'WMDD', 'origin': 'full'}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--parquet', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rows = pq.read_table(a.parquet).to_pylist()
    ref = {}
    for r in rows:
        if r.get('study') != 'convnext':
            continue
        sp = r['source_path']
        m = re.search(r'convnext_output_([A-Za-z0-9]+?)(_nkd)?/([^/]+)/', sp)
        if not m or 'convnext_new' in sp:
            continue
        series, nkd, variant = SERIES.get(m.group(1), m.group(1)), bool(m.group(2)), m.group(3)
        protocol = 'hard_archived' if nkd else ('hard' if series == 'full' else 'kd')
        if r.get('final_acc') is None or r.get('n_epochs') is None or int(r['n_epochs']) < 300:
            status = 'incomplete'
        else:
            status = 'completed'
        name, cls, note = variant, STAGE_CLASS.get(variant), None
        if (series, variant) in CLASS_EXCEPTIONS and protocol in ('kd', 'hard') and not nkd:
            name, cls, note = CLASS_EXCEPTIONS[(series, variant)]
        ref.setdefault(f'{series}/{protocol}', {})[name] = dict(acc=(100 * float(r['final_acc'])) if r.get('final_acc') is not None else None,
                                                                 status=status, n_epochs=r.get('n_epochs'), n_parameters=r.get('n_parameters'),
                                                                 model_class=cls, archived_name=variant, source_path=sp, sha256=r.get('sha256'), note=note)
    out = dict(note=__doc__.strip().split('\n')[0], batch='base', series=ref)
    json.dump(out, open(a.out, 'w'), indent=1)
    for k, v in sorted(ref.items()):
        print(f"{k}: {sum(1 for p in v.values() if p['status'] == 'completed')} completed of {len(v)} points")
    print('wrote', a.out)


if __name__ == '__main__':
    main()
