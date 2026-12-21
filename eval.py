import os
import random
from PIL import Image
import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torchvision import models
from torch.utils.data import Dataset, DataLoader
from utils import get_loops, get_dataset, get_network, get_eval_pool, evaluate_synset, get_daparam, match_loss, get_time, TensorDataset, epoch, DiffAugment, ParamDiffAug
import argparse
import datasets
from torchvision import datasets, transforms

class CustomCIFAR10(Dataset):
    def __init__(self, root_dir, train_ratio=0.8, transform=None):
        """
        自定义加载 CIFAR-10 数据集类，并自行划分为训练集和测试集。

        参数:
        root_dir (str): CIFAR-10 数据集的根目录，包含所有图片。
        train_ratio (float): 训练集所占比例，默认为 0.8。
        transform (callable, optional): 一个函数/转换，可以用来对数据进行预处理。
        """
        self.root_dir = root_dir
        self.train_ratio = train_ratio
        self.transform = transform
        self.classes = os.listdir(root_dir)  # 获取所有类别文件夹名称
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

        self.train_data = []
        self.test_data = []

        self._load_data()

    def _load_data(self):
        for cls in self.classes:
            class_path = os.path.join(self.root_dir, cls)
            images = os.listdir(class_path)
            num_images = len(images)
            random.shuffle(images)

            train_size = int(num_images * self.train_ratio)
            train_images = images[:train_size]
            test_images = images[train_size:]

            for img_name in train_images:
                img_path = os.path.join(class_path, img_name)
                self.train_data.append((img_path, self.class_to_idx[cls]))

            for img_name in test_images:
                img_path = os.path.join(class_path, img_name)
                self.test_data.append((img_path, self.class_to_idx[cls]))

    def __len__(self):
        return len(self.train_data) + len(self.test_data)

    def __getitem__(self, index):
        if index < len(self.train_data):
            img_path, target = self.train_data[index]
        else:
            img_path, target = self.test_data[index - len(self.train_data)]

        # 加载图像
        img = Image.open(img_path).convert('RGB')

        # 如果定义了 transform，则应用 transform
        if self.transform is not None:
            img = self.transform(img)

        return img, target
def main():

    parser = argparse.ArgumentParser(description='Parameter Processing')
    parser.add_argument('--model', type=str, default='ConvNet', help='DC/DSA')
    parser.add_argument('--dataset', type=str, default='CIFAR10', help='DC/DSA')

    parser.add_argument('--i', type=str, default='CIFAR10', help='dataset')
    parser.add_argument('--ipc', type=str, default=50, help='dataset')
    parser.add_argument('--lr_net', type=float, default=0.01, help='learning rate for updating network parameters')
    parser.add_argument('--epoch_eval_train', type=int, default=300, help='epochs to train a model with synthetic data')
    parser.add_argument('--batch_train', type=int, default=256, help='batch size for training networks')
    parser.add_argument('--num_eval', type=int, default=3, help='the number of evaluating randomly initialized models')
    parser.add_argument('--dsa', type=bool, default=False, help='the number of evaluating randomly initialized models')

    args = parser.parse_args()
    args.outer_loop, args.inner_loop = get_loops(args.ipc)
    print('outer loop: {}, inner loop: {}'.format(args.outer_loop, args.inner_loop))

    args.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    ''' Load data '''
    image_size = (32, 32)
    channels = 3
    num_classes = 10
    root_dir = './data/CIFAR10_50_DC'  # 数据集存储的根目录
    transform = transforms.Compose([
        transforms.Resize((32, 32)),  # 调整图片大小到 ResNet-18 的输入大小
        transforms.ToTensor(),  # 将图像转换为张量
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))  # 使用正确的均值和标准差
    ])

    images = []
    labels = []
    folders = sorted([os.path.join(root_dir, folder) for folder in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, folder))])

    for label in range(num_classes):
        class_dir = os.path.join(root_dir,folders[label])
        for img_name in os.listdir(class_dir):
            img_path = os.path.join(class_dir, img_name)
            img = Image.open(img_path).convert('RGB')
            img = transform(img)
            images.append(img)
            labels.append(label)

    images = torch.stack(images).to(args.device)
    labels = torch.tensor(labels).to(args.device)

    model = args.model
    
    model_eval_pool = [model[:model.index('BN')]] if 'BN' in model else [model]
    dst_test = datasets.CIFAR10('./data', train=False, download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(dst_test, batch_size=256, shuffle=False, num_workers=0)
    
    args.dc_aug_param = get_daparam(args.dataset, args.model, model_eval_pool[0], args.ipc) # This augmentation parameter set is only for DC method. It will be muted when args.dsa is True.
    print('DC augmentation parameters: \n', args.dc_aug_param)

    accs = []
    for it_eval in range(args.num_eval):
        net_eval = get_network(model_eval_pool[0], channels, num_classes, image_size).to(args.device) # get a random model
        
        _, acc_train, acc_test = evaluate_synset(it_eval, net_eval, images, labels, testloader, args)
        accs.append(acc_test)
    print('Evaluate %d random %s, mean = %.4f std = %.4f\n-------------------------'%(len(accs), model_eval_pool[0], np.mean(accs), np.std(accs)))


if __name__ == '__main__':
    main()
