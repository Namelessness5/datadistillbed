"""Create three independently sampled, class-balanced Random-50 datasets."""
import argparse
import hashlib
import json
import pickle
import shutil
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

from origin_jobs import atomic_json, seed_hash


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--origin', type=Path, required=True)
    args = ap.parse_args()
    root = args.root
    if (root / 'metadata/datasets.json').exists():
        raise RuntimeError('Dataset manifests already exist; do not resample this experiment')
    for directory in ['metadata', 'datasets', 'logs', 'results', 'pilot']:
        (root / directory).mkdir(parents=True, exist_ok=True)
    summary = []
    for name, nclass, folder, files, labelkey in [
        ('cifar10', 10, 'cifar-10-batches-py', [f'data_batch_{i}' for i in range(1, 6)], b'labels'),
        ('cifar100', 100, 'cifar-100-python', ['train'], b'fine_labels'),
    ]:
        source = args.origin / 'datasets' / name
        chunks, labels = [], []
        for filename in files:
            with (source / folder / filename).open('rb') as f:
                obj = pickle.load(f, encoding='bytes')
            chunks.append(obj[b'data'])
            labels.extend(obj[labelkey])
        pixels = np.concatenate(chunks).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        labels = np.asarray(labels, dtype=np.int64)
        assert len(pixels) == len(labels) == 50000
        assert np.all(np.bincount(labels) == 50000 // nclass)
        original_order = np.argsort(labels, kind='stable')
        inverse_order = np.empty(50000, dtype=np.int64)
        inverse_order[original_order] = np.arange(50000)
        origin_cache = np.load(source / 'train_imagefolder.npy', mmap_mode='r')
        selected_sets = []
        for subset_seed in range(3):
            seed = seed_hash('random50', name, subset_seed)
            rng = np.random.RandomState(seed)
            selected = np.concatenate([np.sort(rng.choice(np.flatnonzero(labels == c), 50, replace=False))
                                       for c in range(nclass)])
            assert len(selected) == len(np.unique(selected)) == 50 * nclass
            assert np.all(np.bincount(labels[selected], minlength=nclass) == 50)
            assert np.array_equal(pixels[selected], origin_cache[inverse_order[selected]])
            base = root / 'datasets' / f's{subset_seed}' / name
            base.mkdir(parents=True, exist_ok=True)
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
                decoded = np.asarray(Image.open(path))
                assert np.array_equal(decoded, pixels[index])
                samples.append(dict(position=position, original_index=int(index),
                                    origin_cache_index=int(inverse_order[index]), label=target,
                                    path=relative, pixel_sha256=hashlib.sha256(decoded.tobytes()).hexdigest()))
            manifest = dict(dataset=name, subset_seed=subset_seed, rng_seed=seed,
                            rng='numpy.random.RandomState / MT19937', sampling='uniform within class, without replacement',
                            ipc=50, count=len(selected), source=str(source),
                            source_manifest=json.loads((source / 'train_manifest.json').read_text()),
                            ordering='numeric class then original global training index', samples=samples)
            atomic_json(base / 'manifest.json', manifest)
            digest = hashlib.sha256((base / 'manifest.json').read_bytes()).hexdigest()
            summary.append(dict(dataset=name, subset_seed=subset_seed, rng_seed=seed, count=len(selected),
                                manifest_sha256=digest, relative_path=str(base.relative_to(root))))
            selected_sets.append(set(map(int, selected)))
            print(name, subset_seed, len(selected), digest, flush=True)
        atomic_json(root / 'metadata' / f'overlap_{name}.json',
                    {f'{a}_{b}': len(selected_sets[a] & selected_sets[b]) for a in range(3) for b in range(a+1, 3)})
    with tarfile.open(root / 'datasets/runtime.tar', 'w') as archive:
        for name, folder in [('cifar10', 'cifar-10-batches-py'), ('cifar100', 'cifar-100-python')]:
            archive.add(args.origin / 'datasets' / name / folder, arcname=f'original/{name}/{folder}')
            for subset_seed in range(3):
                base = root / 'datasets' / f's{subset_seed}' / name
                for filename in ['train_imagefolder.npy', 'train_targets.npy', 'original_indices.npy', 'manifest.json']:
                    archive.add(base / filename, arcname=f's{subset_seed}/{name}/{filename}')
    atomic_json(root / 'metadata/datasets.json', summary)
    print('All 16500 selected pixels/labels verified against original CIFAR and previous origin cache.')


if __name__ == '__main__':
    main()
