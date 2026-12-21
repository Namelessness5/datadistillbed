"""Prepare lossless CIFAR ImageFolders with an explicit, recorded sample order."""
import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision.datasets import CIFAR10, CIFAR100, ImageFolder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--publish-root', help='Copy archives/cache to persistent storage, excluding PNG intermediates')
    args = ap.parse_args()
    root = Path(args.root)
    for name, cls in [('cifar10', CIFAR10), ('cifar100', CIFAR100)]:
        base = root / name
        train = cls(str(base), train=True, download=True)
        cls(str(base), train=False, download=True)
        dest = base / 'train'
        for i, (array, label) in enumerate(zip(train.data, train.targets)):
            folder = dest / f'{label:03d}'
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f'{i:05d}.png'
            if not path.exists():
                Image.fromarray(array).save(path, compress_level=1)
        data = ImageFolder(str(dest))
        indices = [int(Path(p).stem) for p, _ in data.samples]
        assert len(indices) == 50000 and len(set(indices)) == 50000
        # Cache the decoded pixels in precisely ImageFolder order. Training still
        # creates the same PIL images and executes every original transform.
        pixels = np.empty_like(train.data)
        digest = hashlib.sha256()
        for k, ((path, target), i) in enumerate(zip(data.samples, indices)):
            actual = np.asarray(data.loader(path))
            assert target == train.targets[i]
            assert np.array_equal(actual, train.data[i])
            pixels[k] = actual
            digest.update(f'{Path(path).relative_to(dest)} {target}\n'.encode())
        np.save(base / 'train_imagefolder.npy', pixels)
        (base / 'train_manifest.json').write_text(json.dumps({
            'dataset': name, 'count': len(data), 'classes': data.classes,
            'order': 'zero-padded numeric class, then zero-padded original global index',
            'ordered_samples_sha256': digest.hexdigest(),
            'source': cls.url, 'source_md5': cls.tgz_md5,
            'pixel_and_label_verification': 'all 50000 samples passed',
            'reference_order_verified': False,
        }, indent=2) + '\n')
        with tarfile.open(root / f'{name}_runtime.tar', 'w') as archive:
            # Original test batch plus lossless train pixels, only a few files.
            archive.add(base / cls.base_folder, arcname=f'{name}/{cls.base_folder}')
            archive.add(base / 'train_imagefolder.npy', arcname=f'{name}/train_imagefolder.npy')
        if args.publish_root:
            publish = Path(args.publish_root)
            shutil.copytree(base, publish / name, dirs_exist_ok=True,
                            ignore=lambda path, names: ['train'] if Path(path) == base else [])
            (publish / name / 'train').mkdir(exist_ok=True)
            shutil.copy2(root / f'{name}_runtime.tar', publish / f'{name}_runtime.tar')
        print(f'{name}: verified 50000 images, manifest={digest.hexdigest()}', flush=True)


if __name__ == '__main__':
    main()
