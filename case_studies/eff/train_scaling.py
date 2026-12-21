"""Train one EfficientNet scaling configuration at 224 px.

Gradient accumulation averages the micro-batches in each window, including
a partial final window. With --kd, the frozen ResNet-18 teacher and student
receive the same batch and the loss is T^2 x KL(teacher || student).
Results go to <out_dir>/<config>/final.json.
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, models, transforms

from efficientnet_pytorch.model import get_model

CONFIGS = {  # alpha (depth), beta (width), gamma (resolution)
    "C1": (1.00, 1.41, 1.00), "C2": (1.10, 1.35, 1.00), "C3": (1.20, 1.30, 1.00), "C4": (1.30, 1.25, 1.00),
    "C5": (1.40, 1.20, 1.00), "C6": (1.50, 1.15, 1.00), "C7": (1.60, 1.10, 1.00), "C8": (2.00, 1.00, 1.00),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", choices=sorted(CONFIGS), required=True)
    p.add_argument("--data_path", required=True); p.add_argument("--val_path", required=True)
    p.add_argument("--out_dir", required=True, help="series directory; the run goes to <out_dir>/<config>/")
    p.add_argument("--epochs", type=int, default=300); p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--grad_accum", type=int, default=8, help="micro-batches per optimizer step")
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--optimizer", default="adamw", choices=["sgd", "adamw", "rmsprop"])
    p.add_argument("--weight_decay", type=float, default=0.05); p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--warmup_epochs", type=int, default=5); p.add_argument("--eval_every", type=int, default=2)
    p.add_argument("--kd", action="store_true"); p.add_argument("--teacher_path", default="", help="torchvision ResNet-18 state dict; empty = torchvision ImageNet weights")
    p.add_argument("--temp", type=float, default=20.0); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8); p.add_argument("--sd_prob", type=float, default=0.8)
    return p.parse_args()


def count_flops(model, img_size, device):
    """Multiply-accumulates (MACs) of the convolutions and linear layers for one image, counted with forward hooks."""
    macs = []
    def conv_hook(m, i, o):
        k = m.kernel_size[0] * m.kernel_size[1] * (m.in_channels // m.groups)
        macs.append(k * o.numel() / o.shape[0])
    def lin_hook(m, i, o):
        macs.append(m.in_features * m.out_features)
    hs = [m.register_forward_hook(conv_hook) for m in model.modules() if isinstance(m, nn.Conv2d)]
    hs += [m.register_forward_hook(lin_hook) for m in model.modules() if isinstance(m, nn.Linear)]
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, img_size, img_size, device=device))
    for h in hs:
        h.remove()
    return sum(macs)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval(); correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        correct += model(images).argmax(1).eq(labels).sum().item(); total += labels.size(0)
    return 100.0 * correct / total


def main():
    args = parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    alpha, beta, gamma = CONFIGS[args.config]
    img_size = int(224 * gamma)
    run_dir = os.path.join(args.out_dir, args.config); os.makedirs(run_dir, exist_ok=True)
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    train_t = transforms.Compose([transforms.RandomResizedCrop(img_size), transforms.RandomHorizontalFlip(),
                                  transforms.AutoAugment(policy=transforms.AutoAugmentPolicy.IMAGENET), transforms.ToTensor(), transforms.Normalize(mean, std)])
    val_t = transforms.Compose([transforms.Resize(int(img_size * 1.14)), transforms.CenterCrop(img_size), transforms.ToTensor(), transforms.Normalize(mean, std)])
    train_set = datasets.ImageFolder(args.data_path, transform=train_t); test_set = datasets.ImageFolder(args.val_path, transform=val_t)
    assert len(train_set.classes) == len(test_set.classes), "training and validation folders must have the same classes"
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=False)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=max(1, args.workers // 2))

    model = get_model(alpha, beta, gamma, num_classes=len(train_set.classes), sd_prob=args.sd_prob).to(device)
    n_params = sum(p.numel() for p in model.parameters()); macs = count_flops(model, img_size, device); flops = 2 * macs
    teacher = None
    if args.kd:
        if len(train_set.classes) != 1000:
            raise SystemExit("--kd distils from a 1000-class ImageNet ResNet-18: the training folder must hold the 1000 ImageNet classes "
                             f"(found {len(train_set.classes)})")
        if args.teacher_path:
            teacher = models.resnet18(); teacher.load_state_dict(torch.load(args.teacher_path, map_location="cpu"))
        else:
            teacher = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        teacher = teacher.to(device).eval()
        for p in teacher.parameters():
            p.requires_grad = False
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    if args.optimizer == "rmsprop":
        optimizer = optim.RMSprop(model.parameters(), lr=args.lr, alpha=0.9, momentum=0.9, weight_decay=1e-5)
    elif args.optimizer == "adamw":
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=4e-5)
    warm = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=args.warmup_epochs)
    cos = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs - args.warmup_epochs), eta_min=1e-6)
    scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warm, cos], milestones=[args.warmup_epochs]) if args.warmup_epochs > 0 else cos
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    with open(os.path.join(run_dir, "args.json"), "w") as f:
        json.dump(dict(vars(args), alpha=alpha, beta=beta, gamma=gamma, img_size=img_size, n_params=n_params, flops=flops,
                       n_train=len(train_set), n_test=len(test_set), macs=macs, torch=torch.__version__), f, indent=1)
    log = open(os.path.join(run_dir, "log.txt"), "w")
    n_batches = len(train_loader); best = 0.0; acc = None
    for epoch in range(args.epochs):
        model.train(); total_loss = 0.0; optimizer.zero_grad(); t0 = time.time()
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            window = args.grad_accum if (i // args.grad_accum + 1) * args.grad_accum <= n_batches else n_batches - (i // args.grad_accum) * args.grad_accum
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                outputs = model(images)
                if teacher is not None:
                    with torch.no_grad():
                        t_logits = teacher(images).float()
                    loss = F.kl_div(F.log_softmax(outputs.float() / args.temp, dim=1), F.softmax(t_logits / args.temp, dim=1), reduction="batchmean") * (args.temp ** 2)
                else:
                    loss = criterion(outputs, labels)
            scaler.scale(loss / window).backward()
            total_loss += loss.item()
            if (i + 1) % args.grad_accum == 0 or (i + 1) == n_batches:
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad()
        scheduler.step()
        if (epoch + 1) % args.eval_every == 0 or (epoch + 1) == args.epochs:
            acc = evaluate(model, test_loader, device); best = max(best, acc)
            line = f"Epoch {epoch + 1}: Loss={total_loss / n_batches:.4f}, Test Acc={acc:.2f}%, Best Acc={best:.2f}%, time={time.time() - t0:.0f}s\n"
            print(line.strip(), flush=True); log.write(line); log.flush()
    log.close()
    with open(os.path.join(run_dir, "final.json"), "w") as f:
        json.dump(dict(config=args.config, alpha=alpha, beta=beta, gamma=gamma, final_acc=acc, best_acc=best, epochs=args.epochs,
                       n_params=n_params, macs=macs, flops=flops, kd=args.kd, label_protocol='kd' if args.kd else 'hard', seed=args.seed,
                       batch_size=args.batch_size, grad_accum=args.grad_accum, lr=args.lr, optimizer=args.optimizer, temp=args.temp if args.kd else None), f, indent=1)
    print(f"{args.config}: final accuracy {acc:.2f}% (best {best:.2f}%), {n_params / 1e6:.2f}M parameters, {macs / 1e6:.0f} MMACs ({flops / 1e6:.0f} MFLOPs)")


if __name__ == "__main__":
    main()
