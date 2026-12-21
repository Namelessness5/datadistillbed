"""Run the unchanged trainer, using lossless pixels in recorded ImageFolder order.

The cached dataset consumes no RNG. Transforms, PIL RGB pixels, targets, ordering,
batching, workers, seeds, and the training loop are unchanged.
"""
import os
import runpy
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torchvision.datasets


class CachedImageFolder(torch.utils.data.Dataset):
    def __init__(self, root, transform=None, target_transform=None, **kwargs):
        self.root = str(root)
        self.transform = transform
        self.target_transform = target_transform
        name = Path(root).parent.name
        nclass = {'cifar10': 10, 'cifar100': 100}[name]
        self.pixels = np.load(Path(root).parent / 'train_imagefolder.npy', mmap_mode='r')
        self.classes = [f'{i:03d}' for i in range(nclass)]
        self.class_to_idx = {v: i for i, v in enumerate(self.classes)}
        self.targets = np.repeat(np.arange(nclass), 50000 // nclass).tolist()
        assert len(self.pixels) == len(self.targets) == 50000

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        image = Image.fromarray(self.pixels[index])
        target = self.targets[index]
        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            target = self.target_transform(target)
        return image, target


if __name__ == '__main__':
    if not torch.cuda.is_available():
        raise RuntimeError('A Slurm-allocated CUDA GPU is required')
    if os.environ.get('ORIGIN_PIXEL_CACHE', '1') == '1':
        torchvision.datasets.ImageFolder = CachedImageFolder
    runpy.run_module('domainbed.scripts.train', run_name='__main__')
