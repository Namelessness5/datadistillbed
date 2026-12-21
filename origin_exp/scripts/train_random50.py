"""Run the unchanged trainer on a fixed, lossless Random-50 ImageFolder cache."""
import runpy
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torchvision.datasets


class Random50ImageFolder(torch.utils.data.Dataset):
    def __init__(self, root, transform=None, target_transform=None, **kwargs):
        self.root = str(root)
        self.transform, self.target_transform = transform, target_transform
        base = Path(root).parent
        nclass = {'cifar10': 10, 'cifar100': 100}[base.name]
        self.pixels = np.load(base / 'train_imagefolder.npy', mmap_mode='r')
        self.targets = np.load(base / 'train_targets.npy').tolist()
        self.classes = [f'{i:03d}' for i in range(nclass)]
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}
        assert self.pixels.shape == (50 * nclass, 32, 32, 3)
        assert self.pixels.dtype == np.uint8
        assert self.targets == np.repeat(np.arange(nclass), 50).tolist()

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        image, target = Image.fromarray(self.pixels[index]), self.targets[index]
        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            target = self.target_transform(target)
        return image, target


if __name__ == '__main__':
    if not torch.cuda.is_available():
        raise RuntimeError('A Slurm-allocated CUDA GPU is required')
    torchvision.datasets.ImageFolder = Random50ImageFolder
    runpy.run_module('domainbed.scripts.train', run_name='__main__')
