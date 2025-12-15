"""
Edition 5 训练脚本 - 动态缩放架构

网络架构：
- 简单的 U-Net（不需要复杂的 FiLM）
- 所有样本已经"标准化"（物体占 ~60% 图像）
- 网络学习标准化的 swept area

训练特点：
- 真正的尺度不变性
- 可以泛化到任意尺度
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
import json


class SweptAreaDataset(Dataset):
    """Edition 5 数据集"""

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.samples = [f for f in os.listdir(data_dir) if f.startswith('sample_') and f.endswith('.npz')]
        self.samples.sort()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample_path = os.path.join(self.data_dir, self.samples[idx])
        data = np.load(sample_path)

        start_mask = data['start_mask']
        end_mask = data['end_mask']
        swept_mask = data['swept_mask']
        delta_pose = data['delta_pose']

        # 转换为 PyTorch tensors
        input_tensor = torch.stack([
            torch.FloatTensor(start_mask),
            torch.FloatTensor(end_mask)
        ])  # [2, H, W]

        motion_tensor = torch.FloatTensor(delta_pose)  # [3]
        target_tensor = torch.FloatTensor(swept_mask).unsqueeze(0)  # [1, H, W]

        return {
            'input': input_tensor,
            'motion': motion_tensor,
            'target': target_tensor
        }


class SimpleUNet(nn.Module):
    """
    Edition 5: 简化的 U-Net

    由于动态缩放，所有样本已标准化，不需要复杂的尺度处理
    """

    def __init__(self, in_channels=2):
        super().__init__()

        # Encoder
        self.enc1 = self._make_encoder_block(in_channels, 32)
        self.enc2 = self._make_encoder_block(32, 64)
        self.enc3 = self._make_encoder_block(64, 128)
        self.enc4 = self._make_encoder_block(128, 256)

        # Motion embedding
        self.motion_fc = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 256)
        )

        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU()
        )

        # Decoder
        self.dec4 = self._make_decoder_block(512 + 256, 256)
        self.dec3 = self._make_decoder_block(256 + 128, 128)
        self.dec2 = self._make_decoder_block(128 + 64, 64)
        self.dec1 = self._make_decoder_block(64 + 32, 32)

        # Output
        self.out_conv = nn.Conv2d(32, 1, 1)

        self.pool = nn.MaxPool2d(2, 2)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

    def _make_encoder_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU()
        )

    def _make_decoder_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU()
        )

    def forward(self, x, motion):
        """
        Args:
            x: [B, 2, H, W] - start and end masks
            motion: [B, 3] - normalized delta pose

        Returns:
            output: [B, 1, H, W] - predicted swept area
        """
        # Encoder
        e1 = self.enc1(x)  # [B, 32, 128, 128]
        p1 = self.pool(e1)  # [B, 32, 64, 64]

        e2 = self.enc2(p1)  # [B, 64, 64, 64]
        p2 = self.pool(e2)  # [B, 64, 32, 32]

        e3 = self.enc3(p2)  # [B, 128, 32, 32]
        p3 = self.pool(e3)  # [B, 128, 16, 16]

        e4 = self.enc4(p3)  # [B, 256, 16, 16]
        p4 = self.pool(e4)  # [B, 256, 8, 8]

        # Motion embedding
        motion_emb = self.motion_fc(motion)  # [B, 256]
        motion_emb = motion_emb.view(-1, 256, 1, 1).expand(-1, -1, 8, 8)  # [B, 256, 8, 8]

        # Bottleneck (concatenate motion)
        bottleneck_in = p4 + motion_emb  # 直接相加，简单有效
        b = self.bottleneck(bottleneck_in)  # [B, 512, 8, 8]

        # Decoder
        u4 = self.upsample(b)  # [B, 512, 16, 16]
        d4 = self.dec4(torch.cat([u4, e4], dim=1))  # [B, 256, 16, 16]

        u3 = self.upsample(d4)  # [B, 256, 32, 32]
        d3 = self.dec3(torch.cat([u3, e3], dim=1))  # [B, 128, 32, 32]

        u2 = self.upsample(d3)  # [B, 128, 64, 64]
        d2 = self.dec2(torch.cat([u2, e2], dim=1))  # [B, 64, 64, 64]

        u1 = self.upsample(d2)  # [B, 64, 128, 128]
        d1 = self.dec1(torch.cat([u1, e1], dim=1))  # [B, 32, 128, 128]

        # Output
        output = torch.sigmoid(self.out_conv(d1))  # [B, 1, 128, 128]

        return output


def calculate_iou(pred, target, threshold=0.5):
    """计算 IoU"""
    pred_binary = (pred > threshold).float()
    target_binary = target

    intersection = (pred_binary * target_binary).sum()
    union = pred_binary.sum() + target_binary.sum() - intersection

    iou = (intersection + 1e-6) / (union + 1e-6)
    return iou.item()


def train_epoch(model, dataloader, criterion, optimizer, device):
    """训练一个 epoch"""
    model.train()
    total_loss = 0
    total_iou = 0

    for batch in tqdm(dataloader, desc="Training", leave=False):
        inputs = batch['input'].to(device)
        motion = batch['motion'].to(device)
        targets = batch['target'].to(device)

        optimizer.zero_grad()

        # Forward
        outputs = model(inputs, motion)
        loss = criterion(outputs, targets)

        # Backward
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_iou += calculate_iou(outputs, targets)

    avg_loss = total_loss / len(dataloader)
    avg_iou = total_iou / len(dataloader)

    return avg_loss, avg_iou


def validate(model, dataloader, criterion, device):
    """验证"""
    model.eval()
    total_loss = 0
    total_iou = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating", leave=False):
            inputs = batch['input'].to(device)
            motion = batch['motion'].to(device)
            targets = batch['target'].to(device)

            outputs = model(inputs, motion)
            loss = criterion(outputs, targets)

            total_loss += loss.item()
            total_iou += calculate_iou(outputs, targets)

    avg_loss = total_loss / len(dataloader)
    avg_iou = total_iou / len(dataloader)

    return avg_loss, avg_iou


def plot_training_curves(history, save_path='training_curves.png'):
    """绘制训练曲线"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history['train_loss']) + 1)

    # Loss curve
    ax1.plot(epochs, history['train_loss'], 'b-o', label='Train Loss', linewidth=2, markersize=4)
    ax1.plot(epochs, history['val_loss'], 'r-s', label='Val Loss', linewidth=2, markersize=4)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # IoU curve
    ax2.plot(epochs, history['train_iou'], 'b-o', label='Train IoU', linewidth=2, markersize=4)
    ax2.plot(epochs, history['val_iou'], 'r-s', label='Val IoU', linewidth=2, markersize=4)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('IoU', fontsize=12)
    ax2.set_title('Training and Validation IoU', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    # 标注最佳值
    best_val_iou_idx = np.argmax(history['val_iou'])
    best_val_iou = history['val_iou'][best_val_iou_idx]
    ax2.plot(best_val_iou_idx + 1, best_val_iou, 'g*', markersize=15,
             label=f'Best: {best_val_iou:.4f} @ Epoch {best_val_iou_idx + 1}')
    ax2.legend(fontsize=11)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def visualize_validation_samples(model, dataset, device, epoch, save_dir, n_samples=6):
    """每个 epoch 可视化验证集样本"""
    model.eval()
    os.makedirs(save_dir, exist_ok=True)

    # 随机选择样本
    indices = np.random.choice(len(dataset), min(n_samples, len(dataset)), replace=False)

    fig, axes = plt.subplots(n_samples, 4, figsize=(16, n_samples * 4))
    if n_samples == 1:
        axes = axes.reshape(1, -1)

    with torch.no_grad():
        for idx, sample_idx in enumerate(indices):
            sample = dataset[sample_idx]

            inputs = sample['input'].unsqueeze(0).to(device)
            motion = sample['motion'].unsqueeze(0).to(device)
            target = sample['target'].squeeze().cpu().numpy()

            # 预测
            output = model(inputs, motion).squeeze().cpu().numpy()

            # 计算 IoU
            iou = calculate_iou(
                torch.from_numpy(output).unsqueeze(0).unsqueeze(0),
                torch.from_numpy(target).unsqueeze(0).unsqueeze(0)
            )

            # Start mask
            axes[idx, 0].imshow(inputs[0, 0].cpu().numpy(), cmap='Blues', origin='lower')
            axes[idx, 0].set_title('Start', fontsize=10)
            axes[idx, 0].axis('off')

            # End mask
            axes[idx, 1].imshow(inputs[0, 1].cpu().numpy(), cmap='Greens', origin='lower')
            axes[idx, 1].set_title('End', fontsize=10)
            axes[idx, 1].axis('off')

            # Ground truth
            axes[idx, 2].imshow(target, cmap='Reds', origin='lower')
            axes[idx, 2].set_title('Ground Truth', fontsize=10)
            axes[idx, 2].axis('off')

            # Prediction
            axes[idx, 3].imshow(output, cmap='hot', origin='lower', vmin=0, vmax=1)
            axes[idx, 3].set_title(f'Prediction (IoU: {iou:.3f})', fontsize=10)
            axes[idx, 3].axis('off')

    plt.suptitle(f'Epoch {epoch} - Validation Samples', fontsize=14, fontweight='bold')
    plt.tight_layout()

    # 保存
    plt.savefig(f'{save_dir}/epoch_{epoch:03d}.png', dpi=100, bbox_inches='tight')
    plt.close()


def main():
    """主训练循环"""
    print("\n" + "="*60)
    print("Edition 5 - Dynamic Scaling Training")
    print("="*60 + "\n")

    # 配置
    DATA_DIR = 'dataset_ed5'
    BATCH_SIZE = 32
    EPOCHS = 100
    LEARNING_RATE = 1e-3
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"Device: {DEVICE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Epochs: {EPOCHS}\n")

    # 数据集
    print("Loading dataset...")
    dataset = SweptAreaDataset(DATA_DIR)
    print(f"Total samples: {len(dataset)}")

    # 分割训练/验证集
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )

    print(f"Train samples: {train_size}")
    print(f"Val samples: {val_size}\n")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    # 模型
    print("Creating model...")
    model = SimpleUNet(in_channels=2).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}\n")

    # 损失和优化器
    criterion = nn.BCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5
    )

    # 训练
    best_val_iou = 0
    history = {'train_loss': [], 'train_iou': [], 'val_loss': [], 'val_iou': []}

    os.makedirs('models_ed5', exist_ok=True)
    os.makedirs('training_visualizations_ed5', exist_ok=True)

    print("="*60)
    print("Starting training...")
    print("="*60 + "\n")

    for epoch in range(EPOCHS):
        print(f"Epoch {epoch+1}/{EPOCHS}")

        # 训练
        train_loss, train_iou = train_epoch(model, train_loader, criterion, optimizer, DEVICE)

        # 验证
        val_loss, val_iou = validate(model, val_loader, criterion, DEVICE)

        # 记录
        history['train_loss'].append(train_loss)
        history['train_iou'].append(train_iou)
        history['val_loss'].append(val_loss)
        history['val_iou'].append(val_iou)

        # 调整学习率
        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_iou)
        new_lr = optimizer.param_groups[0]['lr']

        print(f"  Train Loss: {train_loss:.4f}, Train IoU: {train_iou:.4f}")
        print(f"  Val Loss: {val_loss:.4f}, Val IoU: {val_iou:.4f}")
        print(f"  Learning Rate: {new_lr:.6f}", end="")
        if new_lr < old_lr:
            print(f" (reduced from {old_lr:.6f})")
        else:
            print()

        # 保存最佳模型
        if val_iou > best_val_iou:
            best_val_iou = val_iou
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_iou': val_iou,
                'edition': 'Edition 5 - Dynamic Scaling'
            }, 'best_model_ed5.pth')
            print(f"  ✓ New best model saved! (IoU: {val_iou:.4f})")

        # 可视化
        plot_training_curves(history, save_path='training_visualizations_ed5/training_curves.png')
        visualize_validation_samples(model, val_dataset, DEVICE, epoch + 1,
                                    'training_visualizations_ed5', n_samples=6)
        print(f"  ✓ Saved visualizations to training_visualizations_ed5/")

        print()

    # 保存最终模型
    torch.save({
        'epoch': EPOCHS,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_iou': val_iou,
        'edition': 'Edition 5 - Dynamic Scaling'
    }, 'models_ed5/final_model.pth')

    # 绘制最终训练曲线
    plot_training_curves(history, save_path='training_visualizations_ed5/training_curves.png')

    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    print(f"Best validation IoU: {best_val_iou:.4f}")
    print(f"Models saved to: models_ed5/")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()
