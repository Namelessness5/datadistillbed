# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""ERM with hard labels or knowledge distillation.

Only plain cross-entropy uses label smoothing. Mixup and CutMix use mixed
one-hot targets. Distillation uses T^2 x KL(teacher || student) on the same
augmented, mixed batch, with optional resizing for each model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import random

import numpy as np

from domainbed import networks
from domainbed import teachers
from domainbed.lib.schedule import ClosedFormLR

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ALGORITHMS = ['ERM']


def get_algorithm_class(algorithm_name):
    """Return the algorithm class with the given name."""
    if algorithm_name not in globals():
        raise NotImplementedError("Algorithm not found: {}".format(algorithm_name))
    return globals()[algorithm_name]


class Algorithm(torch.nn.Module):
    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super(Algorithm, self).__init__()
        self.hparams = hparams

    def update(self, x, y, unlabeled=None):
        raise NotImplementedError

    def predict(self, x):
        raise NotImplementedError


def get_optimizer(params, hparams):
    target_lr = hparams["lr"]
    if hparams["optim"] == "adam":
        return torch.optim.Adam(params, lr=target_lr, weight_decay=hparams['weight_decay'], betas=(0.9, 0.999), eps=1e-08)
    if hparams["optim"] == "sgd":
        return torch.optim.SGD(params, lr=target_lr, weight_decay=hparams['weight_decay'], momentum=hparams.get("momentum", 0.9))
    if hparams["optim"] == "asgd":
        # ASGD receives weight decay only through explicit parameter groups.
        return torch.optim.ASGD(params, lr=target_lr)
    if hparams["optim"] == "adamw":
        return torch.optim.AdamW(params, lr=target_lr, weight_decay=hparams['weight_decay'], betas=(0.9, 0.999), eps=1e-08)
    if hparams["optim"] == "nadam":
        return torch.optim.NAdam(params, lr=target_lr, weight_decay=hparams['weight_decay'], betas=(0.9, 0.999), eps=1e-08,
                                 momentum_decay=hparams.get("momentum_decay", 0.004))
    if hparams["optim"] == "rmsprop":
        return torch.optim.RMSprop(params, lr=target_lr, momentum=hparams.get("momentum", 0.9),
                                   weight_decay=hparams['weight_decay'], eps=0.0316, alpha=0.9)
    if hparams["optim"] == "lbfgs":
        return torch.optim.LBFGS(params, lr=target_lr)
    raise RuntimeError(f"unknown optimizer {hparams['optim']!r}")


def rand_bbox(size, lam):
    W = size[2]
    H = size[3]

    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    cx = np.random.randint(W)
    cy = np.random.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    return bbx1, bby1, bbx2, bby2

def cutmix(images, mode, rand_index=None, lam=None, bbox=None):
    if mode == 'fkd_save':
        rand_index = torch.randperm(images.size()[0]).to(device)
        lam = np.random.beta(1.0, 1.0)
        bbx1, bby1, bbx2, bby2 = rand_bbox(images.size(), lam)
    elif mode == 'fkd_load':
        assert rand_index is not None and lam is not None and bbox is not None
        rand_index = rand_index.to(device)
        lam = lam
        bbx1, bby1, bbx2, bby2 = bbox
    else:
        raise ValueError('mode should be fkd_save or fkd_load')

    images[:, :, bbx1:bbx2, bby1:bby2] = images[rand_index, :, bbx1:bbx2, bby1:bby2]
    # Compute the weight from the pasted area after clipping to the image.
    lam = 1.0 - ((bbx2 - bbx1) * (bby2 - bby1) / float(images.size(2) * images.size(3)))
    return images, rand_index.cpu(), lam, [bbx1, bby1, bbx2, bby2]


def mixup(images, mode, rand_index=None, lam=None):
    if mode == 'fkd_save':
        rand_index = torch.randperm(images.size()[0]).to(device)
        lam = np.random.beta(0.8, 0.8)
    elif mode == 'fkd_load':
        assert rand_index is not None and lam is not None
        rand_index = rand_index.to(device)
        lam = lam
    else:
        raise ValueError('mode should be fkd_save or fkd_load')

    mixed_images = lam * images + (1 - lam) * images[rand_index]
    return mixed_images, rand_index.cpu(), lam, None


def mix_aug(images, mix_type, mode, rand_index=None, lam=None, bbox=None):
    if mix_type == 'mixup':
        return mixup(images, mode, rand_index, lam)

    elif mix_type == 'cutmix':
        return cutmix(images, mode, rand_index, lam, bbox)

    elif mix_type == "mixup_or_cutmix":
        if random.random() < 0.5:
            return mixup(images, mode, rand_index, lam)
        else:
            return cutmix(images, mode, rand_index, lam, bbox)

    else:
        return images, None, None, None
    
class ParamDiffAug:
    def __init__(self):
        self.aug_mode = 'S' # Single
        self.prob_flip = 0.5
        self.ratio_scale = 1.2
        self.ratio_rotate = 15.0
        self.ratio_crop_pad = 0.125
        self.ratio_cutout = 0.5 
        self.ratio_noise = 0.05
        self.brightness = 1.0
        self.saturation = 2.0
        self.contrast = 0.5

def DiffAugment(x, strategy='', seed=-1, param=None):
    if strategy == 'None' or strategy == 'none':
        return x

    if seed == -1:
        param.batchmode = False
    else:
        param.batchmode = True

    param.latestseed = seed

    if strategy:
        if param.aug_mode == 'S':
            pbties = strategy.split('_')
            set_seed_DiffAug(param)
            p = pbties[torch.randint(0, len(pbties), size=(1,)).item()]
            for f in AUGMENT_FNS[p]:
                x = f(x, param)
    return x

def set_seed_DiffAug(param):
    if param.latestseed == -1:
        return
    else:
        torch.random.manual_seed(param.latestseed)
        param.latestseed += 1

# DSA Primitives
def rand_scale(x, param):
    ratio = param.ratio_scale
    set_seed_DiffAug(param)
    sx = torch.rand(x.shape[0]) * (ratio - 1.0/ratio) + 1.0/ratio
    set_seed_DiffAug(param)
    sy = torch.rand(x.shape[0]) * (ratio - 1.0/ratio) + 1.0/ratio
    theta = [[[sx[i], 0,  0], [0,  sy[i], 0],] for i in range(x.shape[0])]
    theta = torch.tensor(theta, dtype=torch.float)
    if param.batchmode: theta[:] = theta[0]
    grid = F.affine_grid(theta, x.shape, align_corners=True).to(x.device)
    return F.grid_sample(x, grid, align_corners=True)

def rand_rotate(x, param):
    ratio = param.ratio_rotate
    set_seed_DiffAug(param)
    theta = (torch.rand(x.shape[0]) - 0.5) * 2 * ratio / 180 * float(np.pi)
    theta = [[[torch.cos(theta[i]), torch.sin(-theta[i]), 0], [torch.sin(theta[i]), torch.cos(theta[i]),  0],]  for i in range(x.shape[0])]
    theta = torch.tensor(theta, dtype=torch.float)
    if param.batchmode: theta[:] = theta[0]
    grid = F.affine_grid(theta, x.shape, align_corners=True).to(x.device)
    return F.grid_sample(x, grid, align_corners=True)

def rand_flip(x, param):
    prob = param.prob_flip
    set_seed_DiffAug(param)
    randf = torch.rand(x.size(0), 1, 1, 1, device=x.device)
    if param.batchmode: randf[:] = randf[0]
    return torch.where(randf < prob, x.flip(3), x)

def rand_brightness(x, param):
    ratio = param.brightness
    set_seed_DiffAug(param)
    randb = torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device)
    if param.batchmode: randb[:] = randb[0]
    return x + (randb - 0.5)*ratio

def rand_saturation(x, param):
    ratio = param.saturation
    x_mean = x.mean(dim=1, keepdim=True)
    set_seed_DiffAug(param)
    rands = torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device)
    if param.batchmode: rands[:] = rands[0]
    return (x - x_mean) * (rands * ratio) + x_mean

def rand_contrast(x, param):
    ratio = param.contrast
    x_mean = x.mean(dim=[1, 2, 3], keepdim=True)
    set_seed_DiffAug(param)
    randc = torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device)
    if param.batchmode: randc[:] = randc[0]
    return (x - x_mean) * (randc + ratio) + x_mean

def rand_crop(x, param):
    ratio = param.ratio_crop_pad
    shift_x, shift_y = int(x.size(2) * ratio + 0.5), int(x.size(3) * ratio + 0.5)
    set_seed_DiffAug(param)
    translation_x = torch.randint(-shift_x, shift_x + 1, size=[x.size(0), 1, 1], device=x.device)
    set_seed_DiffAug(param)
    translation_y = torch.randint(-shift_y, shift_y + 1, size=[x.size(0), 1, 1], device=x.device)
    if param.batchmode:
        translation_x[:] = translation_x[0]
        translation_y[:] = translation_y[0]
    grid_batch, grid_x, grid_y = torch.meshgrid(
        torch.arange(x.size(0), dtype=torch.long, device=x.device),
        torch.arange(x.size(2), dtype=torch.long, device=x.device),
        torch.arange(x.size(3), dtype=torch.long, device=x.device),
        indexing="ij",
    )
    grid_x = torch.clamp(grid_x + translation_x + 1, 0, x.size(2) + 1)
    grid_y = torch.clamp(grid_y + translation_y + 1, 0, x.size(3) + 1)
    x_pad = F.pad(x, [1, 1, 1, 1, 0, 0, 0, 0])
    return x_pad.permute(0, 2, 3, 1).contiguous()[grid_batch, grid_x, grid_y].permute(0, 3, 1, 2)

def rand_cutout(x, param):
    ratio = param.ratio_cutout
    cutout_size = int(x.size(2) * ratio + 0.5), int(x.size(3) * ratio + 0.5)
    set_seed_DiffAug(param)
    offset_x = torch.randint(0, x.size(2) + (1 - cutout_size[0] % 2), size=[x.size(0), 1, 1], device=x.device)
    set_seed_DiffAug(param)
    offset_y = torch.randint(0, x.size(3) + (1 - cutout_size[1] % 2), size=[x.size(0), 1, 1], device=x.device)
    if param.batchmode:
        offset_x[:] = offset_x[0]
        offset_y[:] = offset_y[0]
    grid_batch, grid_x, grid_y = torch.meshgrid(
        torch.arange(x.size(0), dtype=torch.long, device=x.device),
        torch.arange(cutout_size[0], dtype=torch.long, device=x.device),
        torch.arange(cutout_size[1], dtype=torch.long, device=x.device),
        indexing="ij",
    )
    grid_x = torch.clamp(grid_x + offset_x - cutout_size[0] // 2, min=0, max=x.size(2) - 1)
    grid_y = torch.clamp(grid_y + offset_y - cutout_size[1] // 2, min=0, max=x.size(3) - 1)
    mask = torch.ones(x.size(0), x.size(2), x.size(3), dtype=x.dtype, device=x.device)
    mask[grid_batch, grid_x, grid_y] = 0
    return x * mask.unsqueeze(1)

AUGMENT_FNS = {
    'color': [rand_brightness, rand_saturation, rand_contrast],
    'crop': [rand_crop],
    'cutout': [rand_cutout],
    'flip': [rand_flip],
    'scale': [rand_scale],
    'rotate': [rand_rotate],
}


def nats_dsa(x):
    """Original NAS batch transform. NumPy selects the geometry and draws its affine parameters.

    The flip, color changes, crop offsets and cutout use independent per-image PyTorch draws.
    """
    p = ParamDiffAug()
    p.latestseed, p.batchmode = -1, False
    x = rand_flip(x, p)
    for fn in AUGMENT_FNS["color"]:
        x = fn(x, p)
    geometry = ("crop", "scale", "rotate")[np.random.randint(3)]
    if geometry == "crop":
        x = rand_crop(x, p)
    else:
        theta = np.zeros((len(x), 2, 3))
        if geometry == "scale":
            r = p.ratio_scale
            theta[:, 0, 0], theta[:, 1, 1] = np.random.uniform(size=(2, len(x))) * (r - 1 / r) + 1 / r
        else:
            angle = (np.random.uniform(size=len(x)) - 0.5) * 2 * p.ratio_rotate / 180 * np.pi
            theta[:, 0, 0] = theta[:, 1, 1] = np.cos(angle)
            theta[:, 0, 1], theta[:, 1, 0] = -np.sin(angle), np.sin(angle)
        theta = torch.as_tensor(theta, dtype=x.dtype, device=x.device)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, align_corners=False)
    return rand_cutout(x, p).contiguous()


class ERM(Algorithm):
    """Empirical risk minimization with the tricks of the search space (module docstring)."""

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super(ERM, self).__init__(input_shape, num_classes, num_domains, hparams)
        self.featurizer = networks.Featurizer(input_shape, self.hparams, num_classes)
        self.is_nats = hparams["model"] == "nats"
        self.dsa_augment = hparams["augment_type"] == "dsa"
        self.classifier = networks.Classifier(self.featurizer.n_outputs, num_classes, self.hparams['nonlinear_classifier'])
        self.num_classes = num_classes
        if num_classes == self.featurizer.n_outputs:
            self.network = self.featurizer
        else:
            self.network = nn.Sequential(self.featurizer, self.classifier)
        self.use_amp = bool(hparams['use_amp']) and torch.cuda.is_available()
        self.student_size = int(hparams.get("student_input_size") or 0)

        self.kd = bool(hparams.get('knowledge_distillation', False))
        if self.kd:
            if not hparams.get('teacher_model_path'):
                raise ValueError("knowledge_distillation without teacher_model_path")
            self.tmodel, self.teacher_arch = teachers.load_teacher(hparams, num_classes, device)
            self.teacher_fingerprint = teachers.bn_fingerprint(self.tmodel)
            self.T = float(hparams["KD_temperature"])
        else:
            if hparams.get('teacher_model_path'):
                raise ValueError("a teacher path without knowledge_distillation is not allowed")
            self.tmodel = None

        if hparams.get("no_bias_decay", False):
            decay_params, no_decay_params = [], []
            for name, param in self.network.named_parameters():
                if not param.requires_grad:
                    continue
                if param.dim() <= 1 or name.endswith(".bias"):
                    no_decay_params.append(param)
                else:
                    decay_params.append(param)
            params = [{'params': decay_params, 'weight_decay': hparams['weight_decay']},
                      {'params': no_decay_params, 'weight_decay': 0.0}]
        else:
            params = self.network.parameters()
        self.scaler = _grad_scaler(self.use_amp)
        self.optimizer = get_optimizer(params, hparams)
        if hparams.get("use_label_smoothing", False):
            self.criterion = nn.CrossEntropyLoss(label_smoothing=hparams.get("label_smoothing", 0.0))
        else:
            self.criterion = nn.CrossEntropyLoss()
        self.scheduler = ClosedFormLR(self.optimizer, hparams, hparams["epochs"])

    def student_view(self, x):
        if self.student_size and (x.shape[-2] != self.student_size or x.shape[-1] != self.student_size):
            x = F.interpolate(x, size=(self.student_size, self.student_size), mode="bilinear", antialias=True, align_corners=False)
        return x

    def update(self, x, y, unlabeled=None):
        all_x, all_y = x, y
        if self.dsa_augment:
            if self.is_nats:
                all_x = nats_dsa(all_x)
            else:
                all_x = DiffAugment(all_x, 'color_crop_cutout_flip_scale_rotate', param=ParamDiffAug())
        mix_type = self.hparams.get("mix_type", None)
        is_mixed = mix_type is not None
        if is_mixed:
            all_x, rand_index, lam, _ = mix_aug(all_x, mix_type, "fkd_save")
        if not self.kd and (is_mixed or self.is_nats):
            # The NAS trainer uses probability targets even on batches without Mixup.
            all_y = F.one_hot(all_y, num_classes=self.num_classes).float()
            if is_mixed:
                all_y = lam * all_y + (1 - lam) * all_y[rand_index]

        teacher_logits = None
        if self.kd:
            teacher_logits = teachers.teacher_forward(self.tmodel, teachers.teacher_input(all_x, self.hparams), self.hparams)
        x_s = self.student_view(all_x)
        if self.student_size:
            all_x = x = None            # nothing below needs the full-size batch

        with torch.amp.autocast(device_type='cuda', enabled=self.use_amp):
            student_preds = self.network(x_s)
            if self.kd:
                T = self.T
                loss = (T ** 2) * F.kl_div(F.log_softmax(student_preds / T, dim=1), F.softmax(teacher_logits / T, dim=1),
                                           reduction='batchmean')
            elif is_mixed and not self.is_nats:
                loss = soft_cross_entropy(student_preds, all_y)
            else:
                loss = self.criterion(student_preds, all_y)

        self.optimizer.zero_grad()
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return {'loss': loss.item()}

    def update_scheduler(self):
        if self.scheduler is not None:
            self.scheduler.step()

    def current_lr(self):
        return self.optimizer.param_groups[0]["lr"]

    def train(self, mode=True):
        """Student mode; the frozen teacher stays in eval mode whatever is asked."""
        super().train(mode)
        if self.tmodel is not None:
            self.tmodel.eval()
        return self

    def check_teacher(self):
        """Raise if the teacher left eval mode or any of its BatchNorm buffers changed since loading."""
        if self.tmodel is None:
            return None
        if self.tmodel.training:
            raise RuntimeError("the teacher is in training mode")
        fp = teachers.bn_fingerprint(self.tmodel)
        if fp != self.teacher_fingerprint:
            raise RuntimeError("the teacher's BatchNorm statistics changed during training")
        return fp

    def predict(self, x):
        return self.network(self.student_view(x))


def _grad_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def soft_cross_entropy(pred, target):
    """pred: (N, C) logits; target: (N, C) probabilities."""
    return torch.sum(-target * F.log_softmax(pred, dim=-1), dim=-1).mean()
