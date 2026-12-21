"""Load a frozen teacher for distillation and verify its BatchNorm buffers.

Set teacher_arch to override automatic architecture selection.
"""
import hashlib
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from domainbed import networks

ARCHS = ("torchvision_resnet18_imagenet", "torchvision_resnet18", "pickled_module", "cvdd_resnet18", "gvbsm_resnet18",
         "wmdd_resnet18", "wmdd_resnet18_tiny", "sre2l_resnet18")


def infer_arch(path):
    """Infer the teacher architecture from the checkpoint path."""
    if path in ("offcial_resnet18", "official_resnet18"):
        return "torchvision_resnet18_imagenet"
    if "CVDD" in path:
        return "cvdd_resnet18"
    if "GVBSM" in path:
        return "gvbsm_resnet18"
    if "WMDD" in path:
        return "wmdd_resnet18_tiny" if "tiny" in path else "wmdd_resnet18"
    return "sre2l_resnet18"


def _strip_module(sd):
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}


def _resnet_arch(state, fallback):
    """Identify a ResNet-18 layout without relying on method names in filenames."""
    stem = state.get("conv1.weight")
    if stem is None:
        return fallback
    if "linear.weight" in state and "layer2.0.shortcut.0.weight" in state:
        return fallback if fallback in ("cvdd_resnet18", "gvbsm_resnet18") else "cvdd_resnet18"
    if "layer2.0.downsample.conv.weight" in state:
        return "wmdd_resnet18_tiny" if stem.shape[-1] == 3 else "wmdd_resnet18"
    if "fc.weight" in state and "layer2.0.downsample.0.weight" in state:
        return "sre2l_resnet18" if stem.shape[-1] == 3 else "torchvision_resnet18"
    return fallback


def build_teacher(path, num_classes, arch=None, teacher_stem=None):
    path = os.fspath(path)
    automatic = not arch
    arch = arch or infer_arch(path)
    if arch not in ARCHS:
        raise ValueError(f"unknown teacher_arch {arch!r}; known: {ARCHS}")
    if arch == "torchvision_resnet18_imagenet":
        model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        if num_classes != 1000:
            raise ValueError("the ImageNet-pretrained torchvision teacher has 1000 outputs")
        return model, arch
    if not os.path.exists(path):
        raise FileNotFoundError(f"teacher checkpoint not found: {path}")
    if arch == "pickled_module":
        # Only load a trusted full model when the caller explicitly selects it.
        model = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(model, nn.Module):
            raise ValueError(f"{path} is not a pickled module (set teacher_arch for a state dict)")
        return model, arch
    ck = torch.load(path, map_location="cpu", weights_only=True)
    state = _strip_module(ck.get("state_dict", ck.get("model", ck)))
    if automatic:
        arch = _resnet_arch(state, arch)
    if arch in ("cvdd_resnet18", "gvbsm_resnet18"):
        model = networks.Other_ResNet18(num_classes=num_classes)
    elif arch in ("wmdd_resnet18", "wmdd_resnet18_tiny"):
        low_res = arch == "wmdd_resnet18_tiny"
        model = networks.WMDD_resnet18(num_classes=num_classes, low_res=low_res)
        if teacher_stem == "wmdd_official":
            if not low_res:
                raise ValueError("teacher_stem=wmdd_official is the stem of the WMDD Tiny-ImageNet teacher")
            # WMDD's official Tiny-ImageNet stem: 3x3 convolution with stride 2 and padding 3, no max-pool
            model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=3, bias=False)
        elif teacher_stem not in (None, "stride1"):
            raise ValueError(f"unknown teacher_stem {teacher_stem!r}")
    else:
        model = torchvision.models.resnet18(num_classes=num_classes)
        if arch == "sre2l_resnet18":
            model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            model.maxpool = nn.Identity()
    model.load_state_dict(state)
    return model, arch


def load_teacher(hparams, num_classes, device):
    path = hparams["teacher_model_path"]
    model, arch = build_teacher(path, num_classes, hparams.get("teacher_arch"), hparams.get("teacher_stem"))
    model = model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    model.train = _frozen_train.__get__(model, type(model))      # eval mode for the whole run, whatever calls train()
    print(f"teacher: {arch} from {path}" + (" (architecture inferred)" if not hparams.get("teacher_arch") else "")
          + (f", stem {hparams['teacher_stem']}" if hparams.get("teacher_stem") else ""), flush=True)
    return model, arch


def _frozen_train(self, mode=True):
    return nn.Module.train(self, False)


def bn_fingerprint(model):
    """SHA-256 of every BatchNorm buffer (running means, variances, batch counters) of the model."""
    h = hashlib.sha256()
    for mod in model.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            for b in (mod.running_mean, mod.running_var, mod.num_batches_tracked):
                if b is not None:
                    h.update(b.detach().cpu().double().contiguous().numpy().tobytes())
    return h.hexdigest()


def teacher_input(x, hparams):
    """The batch as the teacher sees it: resized (bilinear) when teacher_input_size is set."""
    s = int(hparams.get("teacher_input_size") or 0)
    if s and (x.shape[-2] != s or x.shape[-1] != s):
        x = F.interpolate(x, size=(s, s), mode="bilinear", align_corners=False)
    return x


def teacher_forward(tmodel, x, hparams):
    """Teacher logits in fp32; optionally under fp16 autocast (teacher_amp) and in chunks (teacher_chunk)."""
    if tmodel.training:
        raise RuntimeError("the teacher left eval mode")
    ch = int(hparams.get("teacher_chunk") or 0)
    amp = bool(hparams.get("teacher_amp")) and x.is_cuda
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
        if ch and x.shape[0] > ch:
            z = torch.cat([tmodel(x[i:i + ch]) for i in range(0, x.shape[0], ch)])
        else:
            z = tmodel(x)
    return z.float().detach()


def teacher_accuracy(tmodel, loader, device, hparams):
    """Test accuracy of the teacher on the test loader, with the test images brought to the teacher's training view:
    teacher_input_size if set, else train_view_size (the WMDD Tiny-ImageNet teacher sees 224-px views), else as they are."""
    view = int(hparams.get("teacher_input_size") or 0) or int(hparams.get("train_view_size") or 0)
    hp = dict(hparams, teacher_input_size=view)
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        z = teacher_forward(tmodel, teacher_input(x.float(), hp), hp)
        correct += (z.argmax(1) == y).sum().item(); total += len(y)
    return correct / max(1, total)
