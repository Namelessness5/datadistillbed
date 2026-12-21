"""Decode a multi-formation condensed tensor (NCFM, IDC) into its training images, then write image folders.

    python tools/decode_ncfm.py <file.pt> <out dir> --dataset CIFAR10 [--factor 2] [--normalized]

NCFM stores a grid of sub-images in each condensed image. Following IDC's
decode_zoom, pad the image to a multiple of the factor, split it into a grid
and resize each tile to full resolution with bilinear interpolation.
A factor of two gives four images per stored image. At IPC 50 this gives
200 images per class.
"""
import argparse
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert_tensor_to_folder import load, write_folder   # noqa: E402


def decode_zoom(img, target, factor):
    """IDC multi-formation decoding (img: N x C x H x W, target: N) -> (N x factor^2 images at H x W, targets)."""
    h = img.shape[-1]
    remained = h % factor
    if remained > 0:
        img = F.pad(img, pad=(0, factor - remained, 0, factor - remained), value=0.5)
    s_crop = math.ceil(h / factor)
    n_crop = factor ** 2
    cropped = []
    for i in range(factor):
        for j in range(factor):
            h_loc, w_loc = i * s_crop, j * s_crop
            cropped.append(img[:, :, h_loc:h_loc + s_crop, w_loc:w_loc + s_crop])
    cropped = torch.cat(cropped)
    data_dec = F.interpolate(cropped, size=(h, h), mode="bilinear", align_corners=False)
    target_dec = torch.cat([target for _ in range(n_crop)])
    return data_dec, target_dec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tensor"); ap.add_argument("out"); ap.add_argument("--dataset", required=True)
    ap.add_argument("--factor", type=int, default=2); ap.add_argument("--normalized", action="store_true")
    a = ap.parse_args()
    imgs, labels = load(a.tensor)
    dec, lab = decode_zoom(imgs, labels, a.factor)
    counts = write_folder(dec, lab, a.out, a.dataset, a.normalized)
    print(f"{len(labels)} condensed images -> {len(lab)} decoded images in {a.out} ({len(counts)} classes)")
