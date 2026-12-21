# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""Load a training image folder and its corresponding test set.

Class folders must follow the test label order. Use tools/convert_tensor_to_folder.py
for tensor inputs. NATS uses CIFAR-10 statistics for both CIFAR datasets by default.
Tiny-ImageNet supports a separate training view size for the teacher.
"""
import os
import re

import torch
import torchvision
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from PIL import ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

DATA_ROOT = os.environ.get("DD_DATA_ROOT", os.environ.get("CIFAR_ROOT", "./data"))

DATASETS = ["CIFAR10", "CIFAR100", "TinyImageNet200", "ImageNette", "ImageNet"]
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
STATS = {"CIFAR10": ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
         "CIFAR100": ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
         "TinyImageNet200": (IMAGENET_MEAN, IMAGENET_STD),
         "ImageNette": (IMAGENET_MEAN, IMAGENET_STD),
         "ImageNet": (IMAGENET_MEAN, IMAGENET_STD)}
CLASSES = {"CIFAR10": 10, "CIFAR100": 100, "TinyImageNet200": 200, "ImageNette": 10, "ImageNet": 1000}


class DataError(ValueError):
    pass


def get_dataset_class(dataset_name):
    if dataset_name not in globals():
        raise NotImplementedError("Dataset not found: {}".format(dataset_name))
    return globals()[dataset_name]


def num_environments(dataset_name):
    return len(get_dataset_class(dataset_name).ENVIRONMENTS)


class MultipleDomainDataset:
    N_STEPS = 5001
    CHECKPOINT_FREQ = 100
    N_WORKERS = 8
    ENVIRONMENTS = None
    INPUT_SHAPE = None

    def __getitem__(self, index):
        return self.datasets[index]

    def __len__(self):
        return len(self.datasets)


def get_transforms(mean, std, im_size, aug="none", *, nats=False):
    """(train transform, test transform) for the input size and augmentation type."""
    h, w = (im_size, im_size) if isinstance(im_size, int) else im_size
    base_post = [T.ToTensor(), T.Normalize(mean, std)]
    resize = [] if nats else [T.Resize((h, w))]
    policy = T.AutoAugmentPolicy.CIFAR10 if h <= 32 else T.AutoAugmentPolicy.IMAGENET
    if aug in ("none", "dsa"):          # dsa: the differentiable augmentation runs on the batch (domainbed.algorithms)
        ops = resize
    elif aug == "CropFlip":
        ops = [T.RandomResizedCrop((h, w), scale=(0.08, 1.0)), T.RandomHorizontalFlip()]
    elif aug == "AutoAug":
        ops = [T.RandomResizedCrop((h, w), scale=(0.08, 1.0)), T.RandomHorizontalFlip(), T.AutoAugment(policy=policy)]
    elif aug == "RandAugErasing":
        ops = [T.RandomResizedCrop((h, w), scale=(0.08, 1.0)), T.RandomHorizontalFlip(), T.RandAugment()]
    elif aug == "PadCropFlip":
        ops = resize + [T.RandomCrop((h, w), padding=4), T.RandomHorizontalFlip()]
    else:
        raise DataError(f"unknown augment_type {aug!r}")
    ops = ops + base_post
    if aug == "RandAugErasing":
        ops.append(T.RandomErasing())
    train_transform = T.Compose(ops)
    test_ops = []
    if h > 32:
        test_ops += [T.Resize(int(h * 256 / 224)), T.CenterCrop(h)]
    test_transform = T.Compose(test_ops + base_post)
    return train_transform, test_transform


def _numeric_suffix(name):
    m = re.search(r"(\d+)$", name)
    return int(m.group(1)) if m else None


def check_class_folders(classes, test_classes, num_classes, root):
    """The class folders of a training folder must be `num_classes` folders whose sorted order is the label order of
    the test set: either the test set's own class names, or names whose numeric suffix runs 0 .. num_classes-1 in
    sorted order (`new000`, `new001`, ... as in the public archive)."""
    if len(classes) != num_classes:
        raise DataError(f"{root}: {len(classes)} class folders, expected {num_classes}")
    if test_classes is not None and list(classes) == list(test_classes):
        return "class names equal the test set's"
    nums = [_numeric_suffix(c) for c in classes]
    if nums == list(range(num_classes)):
        return "numeric class folders new000.. in label order"
    raise DataError(f"{root}: class folders {classes[:5]}... neither match the test set's class names "
                    f"({None if test_classes is None else list(test_classes)[:5]}...) nor are numbered 0..{num_classes - 1} in sorted order")


def image_folder(root, transform, num_classes, test_classes=None, expected_size=None, what="training set"):
    """ImageFolder with the guards of the module docstring."""
    root = str(root)
    if root.endswith(".pt") or root.endswith(".pth"):
        raise DataError(f"{root} is a tensor file; the benchmark trains on image folders. Convert it with "
                        "tools/convert_tensor_to_folder.py (NCFM/IDC multi-formation tensors: tools/decode_ncfm.py first)")
    if not os.path.isdir(root):
        raise DataError(f"{what} directory not found: {root}")
    ds = ImageFolder(root, transform=transform)
    if what == "test set":        # the test set defines the label order; only its class count is checked
        if len(ds.classes) != num_classes:
            raise DataError(f"{root}: {len(ds.classes)} class folders, expected {num_classes}")
        rule = "the reference label order"
    else:
        rule = check_class_folders(ds.classes, test_classes, num_classes, root)
    if expected_size is not None and len(ds) != int(expected_size):
        raise DataError(f"{root}: {len(ds)} images, expected {expected_size}")
    print(f"{what}: {root}: {len(ds)} images in {len(ds.classes)} class folders ({rule})", flush=True)
    return ds


def _is_torchvision_cifar_root(root, tag):
    """The full CIFAR training set is requested by naming the torchvision root itself (a directory called cifar10 or
    cifar100); any other directory is a distilled set."""
    return os.path.basename(os.path.normpath(root)) == tag


class _Dataset(MultipleDomainDataset):
    ENVIRONMENTS = ["train", "test"]
    CHECKPOINT_FREQ = 300

    def _resolve(self, hparams, test_dir, default_rel):
        return test_dir or hparams.get("val_dir") or os.path.join(DATA_ROOT, default_rel)


class CIFAR10(_Dataset):
    TAG, NAME = "cifar10", "CIFAR10"

    def __init__(self, root, test_envs, hparams, test_dir=None, expected_train_size=None):
        self.num_classes = CLASSES[self.NAME]
        self.input_shape = (3, 32, 32)
        mean, std = STATS[hparams.get("normalize_stats") or self.NAME]
        aug = hparams.get("augment_type", "none")
        train_t, test_t = get_transforms(mean, std, 32, aug=aug, nats=hparams.get("model") == "nats")
        tv = getattr(torchvision.datasets, self.NAME)
        test_root = test_dir or hparams.get("val_dir") or os.path.join(DATA_ROOT, self.TAG)
        test = tv(root=test_root, train=False, download=True, transform=test_t)
        if _is_torchvision_cifar_root(root, self.TAG):
            if not os.path.isdir(os.path.dirname(os.path.abspath(root))):
                raise DataError(f"parent of the torchvision root does not exist: {root}")
            train = tv(root=root, train=True, download=True, transform=train_t)
            print(f"training set: the full {self.NAME} training set from {root} ({len(train)} images)", flush=True)
            if expected_train_size is not None and len(train) != int(expected_train_size):
                raise DataError(f"{root}: {len(train)} images, expected {expected_train_size}")
        else:
            train = image_folder(root, train_t, self.num_classes, test.classes, expected_train_size)
        self.datasets = [train, test]


class CIFAR100(CIFAR10):
    TAG, NAME = "cifar100", "CIFAR100"


class TinyImageNet200(_Dataset):
    CHECKPOINT_FREQ = 50

    def __init__(self, root, test_envs, hparams, test_dir=None, expected_train_size=None):
        self.num_classes = 200
        self.input_shape = (3, 64, 64)
        mean, std = STATS["TinyImageNet200"]
        aug = hparams.get("augment_type", "none")
        train_t, test_t = get_transforms(mean, std, 64, aug=aug)
        view = int(hparams.get("train_view_size") or 0)
        if view:   # Augment the larger view before resizing for the student.
            train_t, _ = get_transforms(mean, std, view, aug=aug)
        test_root = self._resolve(hparams, test_dir, "tiny-imagenet/val")
        test = image_folder(test_root, test_t, 200, None, None, what="test set")
        train = image_folder(root, train_t, 200, test.classes, expected_train_size)
        self.datasets = [train, test]


class ImageNette(_Dataset):
    def __init__(self, root, test_envs, hparams, test_dir=None, expected_train_size=None):
        self.num_classes = 10
        size = int(hparams.get("input_size") or 0)
        if size not in (128, 224):
            raise DataError("ImageNette needs input_size 128 (ConvNet cells) or 224 (ResNet-18 cells)")
        self.input_shape = (3, size, size)
        mean, std = STATS["ImageNette"]
        train_t, test_t = get_transforms(mean, std, size, aug=hparams.get("augment_type", "none"))
        test = image_folder(self._resolve(hparams, test_dir, "imagenette2/val"), test_t, 10, None, None, what="test set")
        train = image_folder(root, train_t, 10, test.classes, expected_train_size)
        self.datasets = [train, test]


class ImageNet(_Dataset):
    CHECKPOINT_FREQ = 100

    def __init__(self, root, test_envs, hparams, test_dir=None, expected_train_size=None):
        self.num_classes = 1000
        self.input_shape = (3, 224, 224)
        mean, std = STATS["ImageNet"]
        train_t, test_t = get_transforms(mean, std, 224, aug=hparams.get("augment_type", "none"))
        test = image_folder(self._resolve(hparams, test_dir, "imagenet/val"), test_t, 1000, None, None, what="test set")
        train = image_folder(root, train_t, 1000, test.classes, expected_train_size)
        self.datasets = [train, test]
