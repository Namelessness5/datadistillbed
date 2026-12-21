"""Compare cached PIL pixels/transforms/labels and RNG consumption to ImageFolder."""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import ImageFolder

from train_origin import CachedImageFolder

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / 'code'))
from domainbed.datasets import get_transforms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    args = ap.parse_args()
    checked = 0
    for name in ['cifar10', 'cifar100']:
        root = args.root / name / 'train'
        for aug in ['none', 'dsa', 'CropFlip', 'AutoAug', 'RandAugErasing']:
            transform, _ = get_transforms((.5, .5, .5), (.2, .2, .2), 32, aug=aug)
            original = ImageFolder(str(root), transform=transform)
            cached = CachedImageFolder(str(root), transform=transform)
            assert original.targets == cached.targets
            for index in np.linspace(0, 49999, 25, dtype=int):
                def sample(dataset):
                    random.seed(42); np.random.seed(42); torch.manual_seed(42)
                    x, y = dataset[index]
                    return x, y, torch.get_rng_state(), random.getstate(), np.random.get_state()
                a, b = sample(original), sample(cached)
                assert torch.equal(a[0], b[0]) and a[1] == b[1]
                assert torch.equal(a[2], b[2]) and a[3] == b[3]
                assert a[4][0] == b[4][0] and np.array_equal(a[4][1], b[4][1]) and a[4][2:] == b[4][2:]
                checked += 1
    print(f'PASS: {checked} transformed samples match bit for bit; targets and RNG states identical.')


if __name__ == '__main__':
    main()
