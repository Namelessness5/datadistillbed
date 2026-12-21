"""Early-training EL2N in PyTorch; fixed protocol, independent seed ensembles.

Algorithm and scoring hyperparameters follow Paul et al. (NeurIPS 2021).
This is an adaptation, not a bitwise reproduction of the authors' JAX code:
torchvision CIFAR-stem ResNet18, per-image reflect-pad crop/flip on GPU,
all 50,000 training samples each epoch (including the last partial batch).
No test set is loaded. Evaluation scores use clean, normalized training pixels.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from origin_jobs import atomic_json, seed_hash


def read_cifar(origin, name):
    source = origin / 'datasets' / name
    folder, files, key = ('cifar-10-batches-py', [f'data_batch_{i}' for i in range(1, 6)], b'labels') if name == 'cifar10' else ('cifar-100-python', ['train'], b'fine_labels')
    chunks, labels = [], []
    for filename in files:
        with (source / folder / filename).open('rb') as f:
            obj = pickle.load(f, encoding='bytes')
        chunks.append(obj[b'data'])
        labels.extend(obj[key])
    pixels = np.concatenate(chunks).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return pixels, np.asarray(labels, dtype=np.int64)


def el2n(logits, targets):
    return (logits.softmax(1) - F.one_hot(targets, logits.shape[1])).norm(p=2, dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--origin', type=Path, required=True)
    ap.add_argument('--index', type=int, required=True)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--pilot', action='store_true')
    args = ap.parse_args()
    assert 0 <= args.index < 60
    assert args.pilot or args.epochs == 20
    assert torch.cuda.is_available(), 'Run only on a Slurm GPU'
    dataset = ['cifar10', 'cifar100'][args.index // 30]
    subset_seed, member = divmod(args.index % 30, 10)
    seed = seed_hash('el2n50', dataset, subset_seed, member)
    out = args.root / ('pilot/scoring' if args.pilot else 'scoring') / dataset / f's{subset_seed}' / f'm{member:02d}'
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'complete.json').exists():
        print('Already complete', out, flush=True)
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pixels, labels = read_cifar(args.origin, dataset)
    assert pixels.shape == (50000, 32, 32, 3)
    nclass = 10 if dataset == 'cifar10' else 100
    assert np.all(np.bincount(labels) == 50000 // nclass)
    # Keep a single uint8 copy on device and convert only each minibatch.
    images = torch.from_numpy(pixels.copy()).permute(0, 3, 1, 2).contiguous().cuda()
    targets = torch.from_numpy(labels).cuda()
    mean = torch.tensor([.4914, .4822, .4465], device='cuda')[None, :, None, None]
    std = torch.tensor([.2470, .2435, .2616], device='cuda')[None, :, None, None]
    model = resnet18(weights=None, num_classes=nclass)
    model.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    # Initialize the replacement stem consistently with torchvision ResNet.
    nn.init.kaiming_normal_(model.conv1.weight, mode='fan_out', nonlinearity='relu')
    model.cuda()
    optimizer = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9, weight_decay=.0005, nesterov=True)
    protocol = dict(dataset=dataset, subset_seed=subset_seed, member=member, seed=seed,
                    epochs=args.epochs, batch_size=128, lr=.1, momentum=.9, weight_decay=.0005,
                    nesterov=True, scheduler='constant first 20 epochs', amp=False,
                    model='torchvision ResNet18, 3x3 stride1 padding1 stem, no maxpool',
                    normalize_mean=mean.flatten().tolist(), normalize_std=std.flatten().tolist(),
                    augmentation='per-image reflect-pad4 random crop32 and horizontal flip p=0.5',
                    score='L2 norm of softmax minus one-hot; eval mode, no augmentation',
                    order='original CIFAR pickle global training index', samples=50000,
                    source_pixels_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
                    test_data_used=False, pilot=args.pilot, gpu=torch.cuda.get_device_name(),
                    node=os.uname().nodename, slurm_job=os.getenv('SLURM_JOB_ID'))
    atomic_json(out / 'protocol.json', protocol)
    start_epoch = 0
    checkpoint = out / 'resume.pt'
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        assert saved['seed'] == seed
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['cpu_rng'])
        torch.cuda.set_rng_state(saved['cuda_rng'])
        start_epoch = saved['epoch']
    start = time.monotonic()
    coord = torch.arange(32, device='cuda')
    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.monotonic()
        model.train()
        permutation = torch.randperm(len(images), device='cuda')
        losses, correct = torch.zeros((), device='cuda'), torch.zeros((), device='cuda')
        for offset in range(0, len(images), 128):
            indices = permutation[offset:offset+128]
            x, y = images[indices].float().div_(255), targets[indices]
            b = len(x)
            padded = F.pad(x, (4, 4, 4, 4), mode='reflect')
            crops = torch.randint(0, 9, (b, 2), device='cuda')
            x = padded[torch.arange(b, device='cuda')[:, None, None, None],
                       torch.arange(3, device='cuda')[None, :, None, None],
                       crops[:, 0, None, None, None] + coord[None, None, :, None],
                       crops[:, 1, None, None, None] + coord[None, None, None, :]]
            flip = torch.rand(b, device='cuda') < .5
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)
            x = (x - mean) / std
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            losses += loss.detach() * b
            correct += (logits.detach().argmax(1) == y).sum()
        torch.cuda.synchronize()
        row = dict(epoch=epoch+1, loss=losses.item()/50000, accuracy=correct.item()/50000,
                   seconds=time.monotonic()-epoch_start, mem_gib=torch.cuda.max_memory_allocated()/2**30)
        assert np.isfinite(row['loss']), row
        with (out / 'epochs.jsonl').open('a') as f:
            f.write(json.dumps(row)+'\n')
        print(json.dumps(row), flush=True)
        saved = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch+1, seed=seed,
                     cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state())
        torch.save(saved, out / 'resume.tmp')
        (out / 'resume.tmp').replace(checkpoint)
    model.eval()
    scores = []
    with torch.inference_mode():
        for offset in range(0, len(images), 512):
            x = (images[offset:offset+512].float()/255 - mean) / std
            scores.append(el2n(model(x), targets[offset:offset+512]).cpu().numpy())
    scores = np.concatenate(scores)
    assert scores.shape == (50000,) and np.isfinite(scores).all()
    assert scores.min() >= 0 and scores.max() <= np.sqrt(2)+1e-6
    np.save(out / 'scores.npy', scores)
    atomic_json(out / 'complete.json', dict(protocol, elapsed_seconds=time.monotonic()-start,
                completed_epochs=args.epochs, score_min=float(scores.min()), score_max=float(scores.max()),
                scores_sha256=hashlib.sha256((out / 'scores.npy').read_bytes()).hexdigest()))


if __name__ == '__main__':
    main()
