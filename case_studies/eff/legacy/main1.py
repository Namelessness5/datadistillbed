import os
import time
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.amp as amp
from torchvision import datasets, transforms, models
from tqdm import tqdm

from efficientnet_pytorch.model import get_model 

def parse_args():
    parser = argparse.ArgumentParser(description='EfficientNet Scaling & Distillation')
    parser.add_argument('--teacher_path', type=str, default='./checkpoints/resnet18-f37072fd.pth', help='Local ResNet18 teacher checkpoint used with --kd')
    # 路径参数
    parser.add_argument('--data_path', type=str, required=True, help='Train data path')
    parser.add_argument('--val_path', type=str, default="./data/imagenet/val", help='Val data path')
    parser.add_argument('--root_dir', type=str, default='./outputs/eff')
    parser.add_argument('--exp_name', type=str, default='origin')
    
    # 配置参数
    parser.add_argument('--config_idx', type=int, default=None, help='Config index to run (0-9)')
    parser.add_argument('--alpha', type=float, default=None, help='alpha parameter')
    parser.add_argument('--beta', type=float, default=None, help='beta parameter')
    parser.add_argument('--gamma', type=float, default=None, help='gamma parameter')
    
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--optimizer', type=str, default='adamw', choices=['sgd', 'adamw', 'rmsprop'])
    parser.add_argument('--label_smoothing', type=float, default=0.1)
    parser.add_argument('--k', type=int, default=5)
    
    # 蒸馏参数
    parser.add_argument('--kd', action='store_true')
    parser.add_argument('--lambda_kd', type=float, default=1.0)
    parser.add_argument('--temp', type=float, default=20.0)

    # 计算FLOPs参数
    parser.add_argument('--flops_only', action='store_true', help='Only compute FLOPs and parameters, then exit')
    
    return parser.parse_args()

def train_one_epoch(model, teacher, loader, optimizer, scaler, device, args, criterion):
    model.train()
    total_loss = 0
    start_time = time.time()
    
    pbar = tqdm(loader, desc="Training")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        
        with amp.autocast(device_type=device.type):
            outputs = model(images)
            loss_ce = criterion(outputs, labels)
            
            if args.kd and teacher is not None:
                with torch.no_grad():
                    teacher_logits = teacher(images)
                loss_kd = F.kl_div(
                    F.log_softmax(outputs / args.temp, dim=1),
                    F.softmax(teacher_logits / args.temp, dim=1),
                    reduction='batchmean'
                ) * (args.temp ** 2)
                loss = loss_kd
            else:
                loss = loss_ce

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}", b_time=f"{time.time()-start_time:.3f}s")
        start_time = time.time()
        
    return total_loss / len(loader)

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    return 100. * correct / total

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Depth, width and resolution multipliers.
    configs = [
        (1.20, 1.10, 1.15), (1.00, 1.41, 1.00), (1.10, 1.35, 1.00),
        (1.00, 1.00, 1.41), (1.10, 1.00, 1.35), (1.60, 1.10, 1.05),
        (1.00, 1.20, 1.20), (1.30, 1.25, 1.00), (1.40, 1.00, 1.20),
        (1.15, 1.25, 1.15)
    ]
    
    # 确定要运行的配置
    if args.config_idx is not None:
        # 运行单个配置
        if args.config_idx < 0 or args.config_idx >= len(configs):
            raise ValueError(f"config_idx must be between 0 and {len(configs)-1}")
        configs_to_run = [configs[args.config_idx]]
    elif args.alpha is not None and args.beta is not None and args.gamma is not None:
        # 直接指定参数运行
        configs_to_run = [(args.alpha, args.beta, args.gamma)]
    else:
        # 默认运行所有配置（保持向后兼容）
        print("WARNING: Running all configs. Use --config_idx to run specific config.")
        configs_to_run = configs
    
    teacher = None
    if args.kd:
        teacher = models.resnet18().to(device)
        custom_path = args.teacher_path
        teacher.load_state_dict(torch.load(custom_path, map_location=device))
        teacher.eval()

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    for i, (alpha, beta, gamma) in enumerate(configs_to_run):
        # 如果指定了config_idx，i应该等于config_idx
        if args.config_idx is not None:
            i = args.config_idx
            
        exp_dir = os.path.join(args.root_dir, args.exp_name, f"config_{i}")
        os.makedirs(exp_dir, exist_ok=True)
        log_file = open(os.path.join(exp_dir, "results.txt"), "w")
        
        img_size = int(224 * gamma)
        
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(img_size),
            transforms.RandomHorizontalFlip(),
            transforms.AutoAugment(policy=transforms.AutoAugmentPolicy.IMAGENET), 
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        val_transform = transforms.Compose([
            transforms.Resize(int(img_size * 1.14)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        train_set = datasets.ImageFolder(args.data_path, transform=train_transform)
        test_set = datasets.ImageFolder(args.val_path, transform=val_transform)
        train_loader = torch.utils.data.DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=14, pin_memory=True)
        test_loader = torch.utils.data.DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=4)

        model = get_model(alpha, beta, gamma, num_classes=len(train_set.classes), sd_prob=0.8).to(device)
        
        if args.optimizer == 'rmsprop':
            optimizer = optim.RMSprop(model.parameters(), lr=args.lr, alpha=0.9, momentum=0.9, weight_decay=1e-5)
        elif args.optimizer == 'adamw':
            optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
        elif args.optimizer == 'sgd':
            optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=4e-5)
        
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        scaler = amp.GradScaler()

        for epoch in range(args.epochs):
            avg_loss = train_one_epoch(model, teacher, train_loader, optimizer, scaler, device, args, criterion)
            
            scheduler.step()
            
            if (epoch + 1) % args.k == 0 or (epoch + 1) == args.epochs:
                acc = evaluate(model, test_loader, device)
                log_entry = f"Epoch {epoch+1}: Loss={avg_loss:.4f}, Test Acc={acc:.2f}%\n"
                print(log_entry.strip())
                log_file.write(log_entry)
                log_file.flush()

        log_file.close()
        del model
        torch.cuda.empty_cache()

if __name__ == '__main__':
    main()