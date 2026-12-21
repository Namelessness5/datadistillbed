# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved

import os
import torch
from PIL import Image, ImageFile
from torchvision import transforms

_DATA_ROOT = os.environ.get("DD_DATA_ROOT", "./data")
_CIFAR_ROOT = os.environ.get("CIFAR_ROOT", _DATA_ROOT)
import torchvision.datasets.folder
from torch.utils.data import TensorDataset, Subset, ConcatDataset, Dataset
from torchvision.datasets import MNIST, ImageFolder
from torchvision.transforms.functional import rotate
import torch.nn.functional as F
import pickle
import io
import torchvision.transforms as T

# Image-based augmentation expects PIL images.

ImageFile.LOAD_TRUNCATED_IMAGES = True

class Tensordataset(Dataset):
    def __init__(self, images, labels, hparams, dataset="cifar", transform=None): # images: n x c x h x w tensor

        if transform is not None:
            self.t = transform
            self.transform = True 
        else:
            self.transform = False

        self.images = images.detach().float()
        self.labels = labels.detach()

    def __getitem__(self, index):
        img = self.images[index]
        if self.transform:
            img = self.t(img)
        return img, self.labels[index]

    def __len__(self):
        return self.images.shape[0]

DATASETS = [
    "CIFAR10",
    "CIFAR100",
    "TinyImageNet200",
    "ImageNette",
    "ImageNet", 
]

def get_dataset_class(dataset_name):
    """Return the dataset class with the given name."""
    if dataset_name not in globals():
        raise NotImplementedError("Dataset not found: {}".format(dataset_name))
    return globals()[dataset_name]


def num_environments(dataset_name):
    return len(get_dataset_class(dataset_name).ENVIRONMENTS)


class MultipleDomainDataset:
    N_STEPS = 5001           # Default, subclasses may override
    CHECKPOINT_FREQ = 100    # Default, subclasses may override
    N_WORKERS = 8            # Default, subclasses may override
    ENVIRONMENTS = None      # Subclasses should override
    INPUT_SHAPE = None       # Subclasses should override

    def __getitem__(self, index):
        return self.datasets[index]

    def __len__(self):
        return len(self.datasets)


class SingleEnvironmentImageFolder(MultipleDomainDataset):
    def __init__(self, root, test_envs, hparams):
        super().__init__()

        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
        ])

        augment_transform = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.08, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

        ])

        self.datasets = [ImageFolder(os.path.join(root, "train"), transform=augment_transform), ImageFolder(os.path.join(root, "val"), transform=transform)]

        self.input_shape = (3, 224, 224,)
        self.num_classes = len(self.datasets[0].classes)


def get_transforms(mean, std, im_size, aug='none', is_tensor=False):
    if isinstance(im_size, int):
        h, w = im_size, im_size
    else:
        h, w = im_size

    base_pre = []
    base_post = []
    
    if not is_tensor:
        base_post.extend([
            T.ToTensor(),
            T.Normalize(mean, std)
        ])
    
    policy = T.AutoAugmentPolicy.CIFAR10 if h <= 32 else T.AutoAugmentPolicy.IMAGENET

    if aug == 'none' or aug == "dsa":
        ops = []
        if not is_tensor:
            ops.append(T.Resize((h, w)))
        ops.extend(base_post)
        train_transform = T.Compose(ops)

    elif aug == 'CropFlip':
        ops = [
            T.RandomResizedCrop((h, w), scale=(0.08, 1.0)),
            T.RandomHorizontalFlip(),
        ]
        ops.extend(base_post)
        train_transform = T.Compose(ops)

    elif aug == 'AutoAug':
        ops = [
            T.RandomResizedCrop((h, w), scale=(0.08, 1.0)),
            T.RandomHorizontalFlip(),
            T.AutoAugment(policy=policy),
        ]
        ops.extend(base_post)
        train_transform = T.Compose(ops)

    elif aug == 'RandAugErasing':
        ops = [
            T.RandomResizedCrop((h, w), scale=(0.08, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandAugment(),
        ]
        ops.extend(base_post)
        ops.append(T.RandomErasing())
        train_transform = T.Compose(ops)
    
    else:
        raise ValueError(f"未知的 aug 级别: {aug}")
        
    test_ops = []
    if not is_tensor:
        if h > 32: 
            test_ops.append(T.Resize((int(h*256/224))))
            test_ops.append(T.CenterCrop(h))
        test_ops.extend([
            T.ToTensor(),
            T.Normalize(mean, std)
        ])
    else:
        pass 

    test_transform = T.Compose(test_ops)
    
    return train_transform, test_transform


class TinyImageNet200(SingleEnvironmentImageFolder):
    CHECKPOINT_FREQ = 50
    ENVIRONMENTS = ["train", "test"]
    
    def __init__(self, root, test_envs, hparams):
        self.num_classes = 200
        img_size = 64
        if hparams.get("tiny224", False):
            img_size = 224
        self.input_shape = (3, img_size, img_size)
        
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        aug_type = hparams.get("augment_type", "none")

        if "pt" in root:
            all_data = torch.load(root)
            image_array = all_data['imgs']
            labels = all_data['labels']
            
            train_t, _ = get_transforms(mean, std, img_size, aug=aug_type, is_tensor=True)
            
            _, test_t = get_transforms(mean, std, img_size, aug='none', is_tensor=False)
            
            val_dir = hparams.get("val_dir") or os.path.join(_DATA_ROOT, "tiny-imagenet/val")
            self.datasets = [
                Tensordataset(image_array, labels, hparams=hparams, transform=train_t),
                ImageFolder(val_dir, transform=test_t)
            ]
        else:
            train_t, test_t = get_transforms(mean, std, img_size, aug=aug_type, is_tensor=False)

            data_root = "./data/tiny-imagenet" if root == "./data/tiny-imagenet" else root
            train_dir = os.path.join(data_root, "train") if root == "./data/tiny-imagenet" else root
            val_dir = hparams.get("val_dir") or os.path.join(_DATA_ROOT, "tiny-imagenet/val")

            self.datasets = [
                ImageFolder(train_dir, transform=train_t),
                ImageFolder(val_dir, transform=test_t)
            ]


class ImageNet(SingleEnvironmentImageFolder):
    CHECKPOINT_FREQ = 100
    ENVIRONMENTS = ["train", "test"]
    
    def __init__(self, root, test_envs, hparams):
        self.num_classes = 1000
        self.input_shape = (3, 224, 224)
        
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        aug_type = hparams.get("augment_type", "none")
        
        train_t, test_t = get_transforms(mean, std, 224, aug=aug_type, is_tensor=False)

        if "resize" in root:
            self.datasets = [
                ImageFolder(root, transform=train_t), 
                ImageFolder(hparams.get("val_dir") or os.path.join(_DATA_ROOT, "resized_imagenetval"), transform=test_t)
            ]
        else:
            train_root = "./data/imagenettrain" if root == "./data/imagenettrain" else root
            val_root = hparams.get("val_dir") or os.path.join(_DATA_ROOT, "imagenet/val")
            
            self.datasets = [
                ImageFolder(train_root, transform=train_t),
                ImageFolder(val_root, transform=test_t)
            ]


class ImageNette(SingleEnvironmentImageFolder):
    CHECKPOINT_FREQ = 300
    ENVIRONMENTS = ["train", "test"]
    
    def __init__(self, root, test_envs, hparams):
        self.num_classes = 10
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        aug_type = hparams.get("augment_type", "none")
        
        if "pt" in root:
            self.input_shape = (3, 128, 128)
            
            all_data = torch.load(root)
            image_array = all_data['imgs']
            labels = all_data['labels']
            
            train_t, _ = get_transforms(mean, std, 128, aug=aug_type, is_tensor=True)
            _, test_t = get_transforms(mean, std, 128, aug='none', is_tensor=False)
            
            self.datasets = [
                Tensordataset(image_array, labels, hparams=hparams, transform=train_t), 
                ImageFolder(hparams.get("val_dir") or os.path.join(_DATA_ROOT, "imagenette2/val"), transform=test_t)
            ]
        # Accept the explicit ImageNette resolution flag and paths containing 128.
        elif hparams.get("imagenette128", False) or "128" in root:
            self.input_shape = (3, 128, 128)
            
            train_t, test_t = get_transforms(mean, std, 128, aug=aug_type, is_tensor=False)
            
            train_dir = os.path.join("./data/imagenette2", "train") if root == "./data/imagenette2" else root
            val_dir = hparams.get("val_dir") or os.path.join(_DATA_ROOT, "imagenette2/val")
            
            self.datasets = [
                ImageFolder(train_dir, transform=train_t),
                ImageFolder(val_dir, transform=test_t)
            ]
        else:
            self.input_shape = (3, 224, 224)
            
            train_t, test_t = get_transforms(mean, std, 224, aug=aug_type, is_tensor=False)
            
            train_dir = os.path.join("./data/imagenette2", "train") if root == "./data/imagenette2" else root
            val_dir = hparams.get("val_dir") or os.path.join(_DATA_ROOT, "imagenette2/val")
            
            self.datasets = [
                ImageFolder(train_dir, transform=train_t),
                ImageFolder(val_dir, transform=test_t)
            ]



class CIFAR10(SingleEnvironmentImageFolder):
    CHECKPOINT_FREQ = 300
    ENVIRONMENTS = ["train", "test"]
    
    def __init__(self, root, test_envs, hparams):
        self.num_classes = 10
        self.input_shape = (3, 32, 32)
        
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2023, 0.1994, 0.2010)
        aug_type = hparams.get("augment_type", "none")

        if "pt" in root:
            all_data = torch.load(root)
            image_array = all_data['imgs']
            labels = all_data['labels']
            
            train_t, _ = get_transforms(mean, std, 32, aug=aug_type, is_tensor=True)
            # Test transform for CIFAR val from standard dataset
            _, test_t = get_transforms(mean, std, 32, aug='none', is_tensor=False)
            
            self.datasets = [
                Tensordataset(image_array, labels, hparams=hparams, transform=train_t),
                torchvision.datasets.CIFAR10(root=os.path.join(_CIFAR_ROOT, "cifar10"), train=False, download=True, transform=test_t)
            ]
        else:
            train_t, test_t = get_transforms(mean, std, 32, aug=aug_type, is_tensor=False)

            data_root = "data/cifar10" if root == "data/cifar10" else root

            if os.path.isdir(root) and not root.endswith("cifar10"):
                self.datasets = [
                    ImageFolder(root, transform=train_t),
                    torchvision.datasets.CIFAR10(root=os.path.join(_CIFAR_ROOT, "cifar10"), train=False, download=True, transform=test_t)
                ]
            else:
                self.datasets = [
                    torchvision.datasets.CIFAR10(root=data_root, train=True, download=True, transform=train_t),
                    torchvision.datasets.CIFAR10(root=os.path.join(_CIFAR_ROOT, "cifar10"), train=False, download=True, transform=test_t)
                ]


class CIFAR100(SingleEnvironmentImageFolder):
    CHECKPOINT_FREQ = 300
    ENVIRONMENTS = ["train", "test"]
    
    def __init__(self, root, test_envs, hparams):
        self.num_classes = 100
        self.input_shape = (3, 32, 32)
        
        mean = (0.5071, 0.4867, 0.4408)
        std = (0.2675, 0.2565, 0.2761)
        
        aug_type = hparams.get("augment_type", "none")

        if "pt" in root:
            all_data = torch.load(root)
            image_array = all_data['imgs']
            labels = all_data['labels']
            
            train_t, _ = get_transforms(mean, std, 32, aug=aug_type, is_tensor=True)
            _, test_t = get_transforms(mean, std, 32, aug='none', is_tensor=False)
            
            self.datasets = [
                Tensordataset(image_array, labels, hparams=hparams, transform=train_t),
                torchvision.datasets.CIFAR100(root=os.path.join(_CIFAR_ROOT, "cifar100"), train=False, download=True, transform=test_t)
            ]
        else:
            train_t, test_t = get_transforms(mean, std, 32, aug=aug_type, is_tensor=False)

            data_root = "data/cifar100" if root == "data/cifar100" else root

            if os.path.isdir(root) and not root.endswith("cifar100"):
                self.datasets = [
                    ImageFolder(root, transform=train_t),
                    torchvision.datasets.CIFAR100(root=os.path.join(_CIFAR_ROOT, "cifar100"), train=False, download=True, transform=test_t)
                ]
            else:
                self.datasets = [
                    torchvision.datasets.CIFAR100(root=data_root, train=True, download=True, transform=train_t),
                    torchvision.datasets.CIFAR100(root=os.path.join(_CIFAR_ROOT, "cifar100"), train=False, download=True, transform=test_t)
                ]

        
class MultipleEnvironmentImageFolder(MultipleDomainDataset):
    def __init__(self, root, test_envs, augment, hparams):
        super().__init__()
        environments = [f.name for f in os.scandir(root) if f.is_dir()]
        environments = sorted(environments)

        transform = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        augment_transform = transforms.Compose([
            # transforms.Resize((224,224)),
            transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.3, 0.3, 0.3, 0.3),
            transforms.RandomGrayscale(),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        self.datasets = []
        for i, environment in enumerate(environments):

            if augment and (i not in test_envs):
                env_transform = augment_transform
            else:
                env_transform = transform

            path = os.path.join(root, environment)
            env_dataset = ImageFolder(path,
                transform=env_transform)

            self.datasets.append(env_dataset)

        self.input_shape = (3, 224, 224,)
        self.num_classes = len(self.datasets[-1].classes)
