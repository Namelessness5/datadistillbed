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
    parser.add_argument('--data_path', type=str, default="./data/imagenet/train", help='Train data path')
    parser.add_argument('--val_path', type=str, default="./data/imagenet/val", help='Val data path')
    parser.add_argument('--root_dir', type=str, default='./imagenet')
    parser.add_argument('--exp_name', type=str, default='scaling_search')
    
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--optimizer', type=str, default='adamw', choices=['sgd', 'adamw', 'rmsprop'])
    parser.add_argument('--label_smoothing', type=float, default=0.1)
    parser.add_argument('--k', type=int, default=2)
    parser.add_argument('--warmup_epochs', type=int, default=5, help='Number of warmup epochs')

    # 蒸馏参数
    parser.add_argument('--kd', action='store_true')
    parser.add_argument('--lambda_kd', type=float, default=1.0)
    parser.add_argument('--temp', type=float, default=20.0)
    
    # 梯度累积参数
    parser.add_argument('--grad_accum', type=int, default=8, help='Gradient accumulation steps')
    
    return parser.parse_args()

def save_checkpoint(state, filename):
    """保存训练状态到文件"""
    torch.save(state, filename)
    print(f"Checkpoint saved to {filename}")

def load_checkpoint(filename, model, optimizer, scheduler, scaler, device):
    """加载训练状态，返回 epoch 和 best_acc"""
    if os.path.isfile(filename):
        print(f"Loading checkpoint '{filename}'")
        checkpoint = torch.load(filename, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
        start_epoch = checkpoint['epoch']
        best_acc = checkpoint.get('best_acc', 0.0)
        print(f"Loaded checkpoint (epoch {start_epoch}, best_acc {best_acc:.2f}%)")
        return start_epoch, best_acc
    else:
        print(f"No checkpoint found at {filename}, starting from scratch")
        return 0, 0.0

def train_one_epoch(model, teacher, loader, optimizer, scaler, device, args, criterion, accumulation_steps):
    model.train()
    total_loss = 0
    start_time = time.time()
    
    optimizer.zero_grad()
    
    pbar = tqdm(loader, desc="Training")
    for i, (images, labels) in enumerate(pbar):
        images, labels = images.to(device), labels.to(device)
        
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
        
        if (i + 1) % accumulation_steps == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        
        total_loss += loss.item()
        
        current_lr = optimizer.param_groups[0]['lr']
        pbar.set_postfix(
            loss=f"{loss.item():.4f}",
            lr=f"{current_lr:.2e}",
            b_time=f"{time.time()-start_time:.3f}s"
        )
        start_time = time.time()
    
    # 处理末尾剩余梯度
    if (i + 1) % accumulation_steps != 0:
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
        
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
    
    configs = [
        (1.60, 1.10, 1.05), (1.00, 1.20, 1.20), (1.30, 1.25, 1.00), (1.40, 1.00, 1.20), (1.15, 1.25, 1.15)
    ]
    
    teacher = None
    if args.kd:
        teacher = models.resnet18().to(device)
        custom_path = args.teacher_path
        teacher.load_state_dict(torch.load(custom_path, map_location=device))
        teacher.eval()

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    for i, (alpha, beta, gamma) in enumerate(configs):
        i = i + 5
        exp_dir = os.path.join(args.root_dir, args.exp_name, f"config_{i}")
        os.makedirs(exp_dir, exist_ok=True)
        log_file = open(os.path.join(exp_dir, "results.txt"), "w")
        
        checkpoint_path = os.path.join(exp_dir, "latest_checkpoint.pth")
        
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
        train_loader = torch.utils.data.DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=8, pin_memory=True)
        test_loader = torch.utils.data.DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=4)

        model = get_model(alpha, beta, gamma, num_classes=len(train_set.classes), sd_prob=0.8).to(device)
        
        if args.optimizer == 'rmsprop':
            optimizer = optim.RMSprop(model.parameters(), lr=args.lr, alpha=0.9, momentum=0.9, weight_decay=1e-5)
        elif args.optimizer == 'adamw':
            optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
        elif args.optimizer == 'sgd':
            optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=4e-5)
        
        
        # 1. 定义 Warmup Scheduler (从初始 LR 的 1% 增加到 100%)
        warmup_iters = args.warmup_epochs
        scheduler_warmup = optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_iters
        )
        
        # 2. 定义 Cosine Annealing Scheduler
        scheduler_cosine = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=(args.epochs - args.warmup_epochs), eta_min=1e-6
        )
        
        # 3. 组合两者
        scheduler = optim.lr_scheduler.SequentialLR(
            optimizer, 
            schedulers=[scheduler_warmup, scheduler_cosine], 
            milestones=[warmup_iters]
        )
        
        scaler = amp.GradScaler()
        
        # Resume automatically when a checkpoint exists.
        start_epoch, best_acc = load_checkpoint(
            checkpoint_path, model, optimizer, scheduler, scaler, device
        )
        
        # 如果已经完成全部 epoch，跳过该配置
        if start_epoch >= args.epochs:
            print(f"Configuration {i} already completed {args.epochs} epochs, skipping.")
            # 仍然记录一次最终结果
            acc = evaluate(model, test_loader, device)
            log_entry = f"Epoch {args.epochs}: Loss=已完成, Test Acc={acc:.2f}%\n"
            log_file.write(log_entry)
            log_file.flush()
            log_file.close()
            del model
            torch.cuda.empty_cache()
            continue
        
        for epoch in range(start_epoch, args.epochs):          # 从恢复点开始 <-- MODIFIED
            avg_loss = train_one_epoch(
                model, teacher, train_loader, optimizer, scaler, device,
                args, criterion, args.grad_accum
            )
            
            scheduler.step()
            
            if (epoch + 1) % args.k == 0 or (epoch + 1) == args.epochs:
                acc = evaluate(model, test_loader, device)
                if acc > best_acc:
                    best_acc = acc
                log_entry = f"Epoch {epoch+1}: Loss={avg_loss:.4f}, Test Acc={acc:.2f}% (best {best_acc:.2f}%)\n"
                print(log_entry.strip())
                log_file.write(log_entry)
                log_file.flush()
                
                # 保存最新状态
                save_checkpoint({
                    'epoch': epoch + 1,                        # 已完成的 epoch 数
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'scaler_state_dict': scaler.state_dict(),
                    'best_acc': best_acc,
                    'alpha': alpha,
                    'beta': beta,
                    'gamma': gamma,
                }, checkpoint_path)

        log_file.close()
        del model
        torch.cuda.empty_cache()

if __name__ == '__main__':
    main()