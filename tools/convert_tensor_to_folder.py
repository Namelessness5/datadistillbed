"""Convert a tensor dataset to image folders in label order.

Accept a dict with imgs and labels or an (images, labels) pair. Use --normalized
to undo dataset normalization before clipping to [0, 1] and quantizing to 8 bits.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from domainbed.datasets import STATS   # noqa: E402


def load(path):
    d = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(d, dict):
        imgs, labels = d["imgs"] if "imgs" in d else d["images"], d["labels"]
    else:
        imgs, labels = d[0], d[1]
    return imgs.detach().float(), labels.detach().long()


def write_folder(imgs, labels, out, dataset=None, normalized=False, fmt="png"):
    from PIL import Image
    if normalized:
        mean, std = STATS[dataset]
        imgs = imgs * torch.tensor(std).view(1, -1, 1, 1) + torch.tensor(mean).view(1, -1, 1, 1)
    imgs = (imgs.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()
    counts = {}
    for i, (im, y) in enumerate(zip(imgs, labels.tolist())):
        d = os.path.join(out, f"new{y:03d}"); os.makedirs(d, exist_ok=True)
        counts[y] = counts.get(y, 0) + 1
        Image.fromarray(im).save(os.path.join(d, f"img_{i:05d}.{fmt}"))
    return counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tensor"); ap.add_argument("out"); ap.add_argument("--dataset", choices=sorted(STATS), required=True)
    ap.add_argument("--normalized", action="store_true"); ap.add_argument("--format", default="png")
    a = ap.parse_args()
    imgs, labels = load(a.tensor)
    counts = write_folder(imgs, labels, a.out, a.dataset, a.normalized, a.format)
    print(f"{len(labels)} images -> {a.out}: {len(counts)} classes, {min(counts.values())} to {max(counts.values())} images per class")
