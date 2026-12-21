"""Freeze class-balanced top-EL2N IPC50 from three independent ten-model ensembles."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np
from PIL import Image

from origin_jobs import atomic_json, seed_hash
from score_el2n import read_cifar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--origin', type=Path, required=True)
    args = ap.parse_args()
    root = args.root
    if (root / 'metadata/datasets.json').exists():
        raise RuntimeError('Datasets already frozen; refusing reselection')
    summary = []
    for name, nclass in [('cifar10', 10), ('cifar100', 100)]:
        pixels, labels = read_cifar(args.origin, name)
        order = np.argsort(labels, kind='stable')
        inverse_order = np.empty(50000, dtype=np.int64)
        inverse_order[order] = np.arange(50000)
        original = args.origin / 'datasets' / name
        cache = np.load(original / 'train_imagefolder.npy', mmap_mode='r')
        selected_sets = []
        for subset_seed in range(3):
            scores, members = [], []
            for member in range(10):
                base = root / 'scoring' / name / f's{subset_seed}' / f'm{member:02d}'
                completed = json.loads((base / 'complete.json').read_text())
                assert completed['completed_epochs'] == 20 and not completed['pilot']
                assert completed['dataset'] == name and completed['subset_seed'] == subset_seed
                assert completed['member'] == member
                assert completed['seed'] == seed_hash('el2n50', name, subset_seed, member)
                assert completed['source_pixels_sha256'] == hashlib.sha256(pixels.tobytes()).hexdigest()
                assert completed['scores_sha256'] == hashlib.sha256((base/'scores.npy').read_bytes()).hexdigest()
                s = np.load(base / 'scores.npy')
                assert s.shape == (50000,) and np.isfinite(s).all()
                scores.append(s)
                members.append(completed)
            average = np.stack(scores).astype(np.float64).mean(axis=0)
            # Descending score; exact ties are resolved by original index.
            selected = []
            for label in range(nclass):
                candidates = np.flatnonzero(labels == label)
                ranked = candidates[np.lexsort((candidates, -average[candidates]))]
                selected.extend(sorted(ranked[:50].tolist()))
            selected = np.asarray(selected, dtype=np.int64)
            assert len(selected) == len(np.unique(selected)) == 50 * nclass
            assert np.all(np.bincount(labels[selected], minlength=nclass) == 50)
            assert np.array_equal(pixels[selected], cache[inverse_order[selected]])
            base = root / 'datasets' / f's{subset_seed}' / name
            base.mkdir(parents=True, exist_ok=True)
            np.save(base / 'scores_mean.npy', average)
            np.save(base / 'train_imagefolder.npy', pixels[selected])
            np.save(base / 'train_targets.npy', labels[selected])
            np.save(base / 'original_indices.npy', selected)
            samples = []
            for position, index in enumerate(selected):
                target = int(labels[index])
                relative = f'{target:03d}/{index:05d}.png'
                path = base / 'train' / relative
                path.parent.mkdir(exist_ok=True, parents=True)
                Image.fromarray(pixels[index]).save(path, compress_level=1)
                with Image.open(path) as im:
                    decoded = np.asarray(im)
                assert np.array_equal(decoded, pixels[index])
                samples.append(dict(position=position, original_index=int(index), label=target,
                                    origin_cache_index=int(inverse_order[index]), score=float(average[index]),
                                    path=relative, pixel_sha256=hashlib.sha256(decoded.tobytes()).hexdigest()))
            manifest = dict(dataset=name, subset_seed=subset_seed, method='EL2N', ipc=50, count=len(selected),
                            sampling='top 50 mean L2 error scores within each class; ties by original index',
                            ensemble_size=10, scoring_epochs=20, scoring_members=members,
                            source=str(original), source_manifest=json.loads((original/'train_manifest.json').read_text()),
                            ordering='numeric class then original global training index', samples=samples)
            atomic_json(base / 'manifest.json', manifest)
            digest = hashlib.sha256((base / 'manifest.json').read_bytes()).hexdigest()
            summary.append(dict(dataset=name, subset_seed=subset_seed, count=len(selected),
                                manifest_sha256=digest, relative_path=str(base.relative_to(root))))
            selected_sets.append(set(map(int, selected)))
            print(name, subset_seed, len(selected), digest, flush=True)
        overlap = {}
        for a in range(3):
            for b in range(a+1, 3):
                assert selected_sets[a] != selected_sets[b], 'Independent ensembles unexpectedly produced identical subsets'
                intersection = len(selected_sets[a] & selected_sets[b])
                overlap[f'{a}_{b}'] = dict(intersection=intersection, count=50*nclass,
                                          fraction=intersection/(50*nclass),
                                          jaccard=intersection/len(selected_sets[a] | selected_sets[b]))
        atomic_json(root / 'metadata' / f'overlap_{name}.json', overlap)
    with tarfile.open(root / 'datasets/runtime.tar', 'w') as archive:
        for name, folder in [('cifar10', 'cifar-10-batches-py'), ('cifar100', 'cifar-100-python')]:
            archive.add(args.origin / 'datasets' / name / folder, arcname=f'original/{name}/{folder}')
            for subset_seed in range(3):
                base = root / 'datasets' / f's{subset_seed}' / name
                for filename in ['train_imagefolder.npy', 'train_targets.npy', 'original_indices.npy', 'manifest.json']:
                    archive.add(base / filename, arcname=f's{subset_seed}/{name}/{filename}')
    atomic_json(root / 'metadata/datasets.json', summary)
    print('All 16500 selected pixels and labels verified against original CIFAR and origin cache.')


if __name__ == '__main__':
    main()
