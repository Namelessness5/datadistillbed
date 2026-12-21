# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.autograd as autograd
import torchvision
from torch.nn.functional import one_hot
import random

import copy
import numpy as np
try:
    from backpack import backpack, extend
    from backpack.extensions import BatchGrad
except:
    backpack = None

from domainbed import networks
from domainbed.lib.misc import (
    random_pairs_of_minibatches, split_meta_train_test,
    MovingAverage, l2_between_dicts, proj, Nonparametric
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ALGORITHMS = [
    'ERM'
]

def get_algorithm_class(algorithm_name):
    """Return the algorithm class with the given name."""
    if algorithm_name not in globals():
        raise NotImplementedError("Algorithm not found: {}".format(algorithm_name))
    return globals()[algorithm_name]

class Algorithm(torch.nn.Module):
    """
    A subclass of Algorithm implements a domain generalization algorithm.
    Subclasses should implement the following:
    - update()
    - predict()
    """
    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super(Algorithm, self).__init__()
        self.hparams = hparams

    def update(self, minibatches, unlabeled=None):
        """
        Perform one update step, given a list of (x, y) tuples for all
        environments.

        Admits an optional list of unlabeled minibatches from the test domains,
        when task is domain_adaptation.
        """
        raise NotImplementedError

    def predict(self, x):
        raise NotImplementedError


def get_optimizer(params, hparams):
    target_lr = hparams["lr"]
    if hparams["optim"] == "adam":
        optimizer = torch.optim.Adam(
            params,
            lr=target_lr,
            weight_decay=hparams['weight_decay'],
            betas=(0.9, 0.999), eps=1e-08
        )
    elif hparams["optim"] == "sgd":
        optimizer = torch.optim.SGD(
            params,
            lr=target_lr,
            weight_decay=hparams['weight_decay'],
            momentum=hparams.get("momentum", 0.9)
        )
    elif hparams["optim"] == "asgd":
        optimizer = torch.optim.ASGD(
            params,
            lr=target_lr,
        )
    elif hparams["optim"] == "adamw":
        optimizer = torch.optim.AdamW(
            params,
            lr=target_lr,
            weight_decay=hparams['weight_decay'],
            betas=(0.9, 0.999), eps=1e-08,
        )
    elif hparams["optim"] == "nadam":
        optimizer = torch.optim.NAdam(
            params,
            lr=target_lr,
            weight_decay=hparams['weight_decay'],
            betas=(0.9, 0.999), eps=1e-08,
            momentum_decay=hparams.get("momentum_decay", 0.004)
        )
    elif params["optim"] == "rmsprop":
        optimizer = torch.optim.RMSprop(
            params, 
            lr=target_lr, 
            momentum=hparams.get("momentum", 0.9), 
            weight_decay=hparams['weight_decay'], eps=0.0316, alpha=0.9
        )
    elif hparams["optim"] == "lbfgs":
        optimizer = torch.optim.LBFGS(
            params,
            lr=target_lr
        )
    return optimizer


def get_scheduler(optimizer, hparams):
    after_warmup_epoch = hparams["epochs"] - hparams.get("lr_warmup_epochs", 0.0)
    
    # 处理 Warmup 计算
    if hparams.get('use_warm_up', False):
        hparams['lr_warmup_epochs'] = max(1, hparams.get('warm_up_ratio', 0.0) * hparams["epochs"])

    # --- 主要调度器逻辑 ---
    if hparams["scheduler"] == "steplr":
        main_lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=(after_warmup_epoch // 3), gamma=0.1)
    
    elif hparams["scheduler"] == "cosineannealinglr":
        main_lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=after_warmup_epoch, eta_min=0.0
        )
        
    elif hparams["scheduler"] == "ncfm_steplr":
        main_lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[
                after_warmup_epoch // 5,
                2 * after_warmup_epoch // 5,
                3 * after_warmup_epoch // 5,
                4 * after_warmup_epoch // 5,
            ],
            gamma=0.5,
        )
    elif hparams["scheduler"] == "dm_steplr":
        main_lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[
                after_warmup_epoch // 2
            ],
            gamma=0.1,
        )
        
    elif hparams["scheduler"] == "exponentiallr":
        main_lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.98)
        
    elif hparams["scheduler"] == "polynomiallr":
        main_lr_scheduler = torch.optim.lr_scheduler.PolynomialLR(optimizer, 
            total_iters=after_warmup_epoch, 
            power=0.9
            )
            
    elif hparams["scheduler"] == "linearlr":
        main_lr_scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, 
            total_iters=after_warmup_epoch, 
            start_factor=1.0, end_factor=0.0)

    elif hparams["scheduler"] == "constant":
        main_lr_scheduler = torch.optim.lr_scheduler.ConstantLR(
            optimizer, 
            factor=1.0, 
            total_iters=int(after_warmup_epoch) + 10
        )
        
    else:
        name = hparams["scheduler"]
        raise RuntimeError(
            f"Invalid lr scheduler '{name}'. Supported: StepLR, CosineAnnealingLR, ExponentialLR, constant, etc."
        )

    # --- Warmup 逻辑 ---
    if hparams.get("lr_warmup_epochs", 0) > 0:
        if hparams["lr_warmup_method"] == "linear":
            warmup_lr_scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.01, total_iters=hparams.get("lr_warmup_epochs", 0)
            )
        elif hparams["lr_warmup_method"] == "constant":
            warmup_lr_scheduler = torch.optim.lr_scheduler.ConstantLR(
                optimizer, factor=0.01, total_iters=hparams.get("lr_warmup_epochs", 0)
            )
        else:
            name = hparams["lr_warmup_method"]
            raise RuntimeError(
                f"Invalid warmup lr method '{name}'. Only linear and constant are supported."
            )
        
        # 串联 Warmup 和 主调度器
        lr_scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_lr_scheduler, main_lr_scheduler], milestones=[hparams.get("lr_warmup_epochs", 0)]
        )
    else:
        lr_scheduler = main_lr_scheduler
        
    return lr_scheduler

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

class ERM(Algorithm):
    """
    Empirical Risk Minimization (ERM)
    """

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super(ERM, self).__init__(input_shape, num_classes, num_domains,
                                  hparams)
        self.featurizer = networks.Featurizer(input_shape, self.hparams, num_classes)
        self.dsa_augment = hparams["augment_type"] == "dsa"
        if self.dsa_augment:
            self.dsa_aug = networks.DiffAug()
        self.classifier = networks.Classifier(
            self.featurizer.n_outputs,
            num_classes,
            self.hparams['nonlinear_classifier'])
        self.num_classes = num_classes
        if num_classes == self.featurizer.n_outputs:
            self.network = self.featurizer
        else:
            self.network = nn.Sequential(self.featurizer, self.classifier)
        if hparams['use_amp']:
            self.use_amp = True
        else:
            self.use_amp = False
        if hparams.get('knowledge_distillation', False) and hparams.get('teacher_model_path', False):
            # print("loading teacher model")
            self.kd = True
            if hparams['teacher_model_path'] == "offcial_resnet18":
                self.tmodel = torchvision.models.resnet18(pretrained=True)  
            elif hparams['teacher_model_path'] == "reproduced_resnet18_tiny":
                self.tmodel = networks.WMDD_resnet18()   
            elif ".pth" not in hparams['teacher_model_path']:
                self.tmodel = torch.load(hparams['teacher_model_path'])
            else:
                checkpoint = torch.load(hparams['teacher_model_path'], weights_only=False)
                if "CVDD" in hparams['teacher_model_path'] or "GVBSM" in hparams['teacher_model_path']:
                    self.tmodel = networks.Other_ResNet18(num_classes=num_classes)
                    self.tmodel.load_state_dict(checkpoint)
                elif "WMDD" in hparams['teacher_model_path']:
                    if "tiny" in hparams['teacher_model_path']:
                        self.tmodel = networks.WMDD_resnet18(num_classes=num_classes, low_res=True)
                        if hparams.get('tiny224', False):
                            # Teacher was trained on 224x224 with stride=2, padding=3 (not low_res stride=1)
                            self.tmodel.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=3, bias=False)
                    else:
                        self.tmodel = networks.WMDD_resnet18(num_classes=num_classes, low_res=False)
                    self.tmodel.load_state_dict(checkpoint['model'])
                else:
                    self.tmodel = torchvision.models.get_model("resnet18", num_classes=num_classes)
                    self.tmodel.conv1 = nn.Conv2d(3, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)
                    self.tmodel.maxpool = nn.Identity()
                    self.tmodel = nn.DataParallel(self.tmodel)
                    
                    self.tmodel.load_state_dict(checkpoint["state_dict"])

            
            self.tmodel.eval()
            for param in self.tmodel.parameters():
                param.requires_grad = False
        else:
            self.kd = False

        if hparams.get("no_bias_decay", False):
            decay_params = []
            no_decay_params = []
            for name, param in self.network.named_parameters():
                if not param.requires_grad:
                    continue
                if param.dim() <= 1 or name.endswith(".bias"):
                    no_decay_params.append(param)
                else:
                    decay_params.append(param)
            
            optimizer_grouped_parameters = [
                {'params': decay_params, 'weight_decay': hparams['weight_decay']},
                {'params': no_decay_params, 'weight_decay': 0.0}
            ]
            params = optimizer_grouped_parameters
        else:
            params = self.network.parameters()
        # print(sum(p.numel() for p in self.network.parameters() if p.requires_grad))
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)
        self.optimizer = get_optimizer(params, hparams)
        if hparams.get("use_label_smoothing", False):
            self.criterion = nn.CrossEntropyLoss(label_smoothing=hparams.get("label_smoothing", 0.0))
        else:
            self.criterion = nn.CrossEntropyLoss()
        self.scheduler = get_scheduler(self.optimizer, hparams)
        
    def update(self, x,y, unlabeled=None):
        all_x = x
        all_y = y
        
        if self.dsa_augment:
            all_x = DiffAugment(all_x, 'color_crop_cutout_flip_scale_rotate', param=ParamDiffAug())
            # all_x = self.dsa_aug(all_x)
        
        mix_type = self.hparams.get("mix_type", None)
        is_mixed = mix_type is not None
        
        if is_mixed:
            all_x, rand_index, lam, _ = mix_aug(all_x, mix_type, "fkd_save")

            target_one_hot = F.one_hot(all_y, num_classes=self.num_classes).float()
            mixed_gt = lam * target_one_hot + (1 - lam) * target_one_hot[rand_index]
        else:
            mixed_gt = all_y

        teacher_logits = None
        if self.kd:
            with torch.no_grad():
                teacher_logits = self.tmodel(all_x).detach()

        with torch.amp.autocast(device_type='cuda', enabled=self.use_amp):
            student_preds = self.predict(all_x)
            if self.kd:
                T = self.hparams.get("KD_temperature", 20)
                alpha = self.hparams.get("KD_alpha", 1.0)
                kd_loss = (T ** 2) * F.kl_div(
                    F.log_softmax(student_preds / T, dim=1),
                    F.softmax(teacher_logits / T, dim=1),
                    reduction='batchmean'
                )
                if alpha < 1.0:
                    ce_loss = soft_cross_entropy(student_preds, mixed_gt) if is_mixed else self.criterion(student_preds, all_y)
                    loss = alpha * kd_loss + (1.0 - alpha) * ce_loss
                else:
                    loss = kd_loss
            else:
                if is_mixed:
                    loss = soft_cross_entropy(student_preds, mixed_gt)
                else:
                    loss = self.criterion(student_preds, mixed_gt)

        self.optimizer.zero_grad()
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()

        return {'loss': loss.item()}
    def update_scheduler(self):
        if self.scheduler is not None:
            self.scheduler.step()

    def predict(self, x):
        return self.network(x)


def soft_cross_entropy(pred, target):
    """
    pred: (N, C) logits
    target: (N, C) probabilities
    """
    return torch.sum(-target * F.log_softmax(pred, dim=-1), dim=-1).mean()