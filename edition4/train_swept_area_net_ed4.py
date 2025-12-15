"""
Edition 4: Scale-Aware Neural Network Training
尺度感知神经网络训练脚本

核心架构：
1. FiLM 层根据尺度特征调制特征
2. 相对归一化 + 显式尺度信息
3. 能泛化到未见过的尺度
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import json
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


class SweptAreaDataset(Dataset):
    """Swept Area 資料集 - Edition 4"""

    def __init__(self, data_dir: str, split: str = 'train', train_ratio: float = 0.7):
        self.data_dir = data_dir
        self.samples_dir = os.path.join(data_dir, 'samples')

        # 載入配置
        with open(os.path.join(data_dir, 'config.json'), 'r') as f:
            self.config = json.load(f)

        # 獲取所有樣本檔案
        all_samples = sorted([f for f in os.listdir(self.samples_dir) if f.endswith('.npz')])
        n_samples = len(all_samples)

        # 分割資料集
        n_train = int(n_samples * train_ratio)
        n_val = int(n_samples * (1 - train_ratio) / 2)

        if split == 'train':
            self.samples = all_samples[:n_train]
        elif split == 'val':
            self.samples = all_samples[n_train:n_train + n_val]
        else:  # test
            self.samples = all_samples[n_train + n_val:]

        print(f"{split.upper()} set: {len(self.samples)} samples (Edition 4)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        # 載入樣本
        sample_path = os.path.join(self.samples_dir, self.samples[idx])
        data = np.load(sample_path)

        # 準備輸入
        start_mask = data['start_mask'].astype(np.float32)
        end_mask = data['end_mask'].astype(np.float32)

        # ⭐ Edition 4: 相对归一化的 delta 和尺度特征
        delta_pose = data['delta_pose'].astype(np.float32)
        scale_features = data['scale_features'].astype(np.float32)

        # 準備輸出
        swept_mask = data['swept_mask'].astype(np.float32)

        # 轉換為 PyTorch tensors
        input_tensor = torch.stack([
            torch.FloatTensor(start_mask),
            torch.FloatTensor(end_mask)
        ])  # [2, H, W]

        motion_tensor = torch.FloatTensor(delta_pose)  # [3]
        scale_tensor = torch.FloatTensor(scale_features)  # [6]
        target_tensor = torch.FloatTensor(swept_mask).unsqueeze(0)  # [1, H, W]

        return {
            'input': input_tensor,
            'motion': motion_tensor,
            'scale_features': scale_tensor,  # ⭐ 新增
            'target': target_tensor
        }


class FiLMLayer(nn.Module):
    """
    Feature-wise Linear Modulation (FiLM) Layer
    根据尺度特征调制特征图
    """

    def __init__(self, num_channels, condition_dim):
        super().__init__()

        # 生成 γ（scale）和 β（shift）
        self.gamma_gen = nn.Linear(condition_dim, num_channels)
        self.beta_gen = nn.Linear(condition_dim, num_channels)

    def forward(self, x, condition):
        """
        Args:
            x: [B, C, H, W] - 特征图
            condition: [B, D] - 条件向量（尺度嵌入）

        Returns:
            调制后的特征图
        """
        # 生成 γ 和 β
        gamma = self.gamma_gen(condition).unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]
        beta = self.beta_gen(condition).unsqueeze(-1).unsqueeze(-1)    # [B, C, 1, 1]

        # FiLM 调制：γ * x + β
        return gamma * x + beta


class ScaleAwareSweptAreaNet(nn.Module):
    """
    ⭐ Edition 4: Scale-Aware Swept Area Network

    核心改进：
    1. 尺度编码器：将尺度特征编码为高维表示
    2. FiLM 层：根据尺度动态调制特征
    3. 泛化能力强：能处理未见过的尺度
    """

    def __init__(self, in_channels=2):
        super().__init__()

        # ===== 尺度编码器 =====
        self.scale_encoder = nn.Sequential(
            nn.Linear(6, 64),  # 6 个尺度特征
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 256)
        )

        # ===== U-Net Encoder =====
        self.enc1 = self.conv_block(in_channels + 3, 64)  # +3 for motion
        self.enc2 = self.conv_block(64, 128)
        self.enc3 = self.conv_block(128, 256)
        self.enc4 = self.conv_block(256, 512)

        # ===== FiLM 层（根据尺度调制特征）=====
        self.film1 = FiLMLayer(64, 256)
        self.film2 = FiLMLayer(128, 256)
        self.film3 = FiLMLayer(256, 256)
        self.film4 = FiLMLayer(512, 256)

        # ===== Bottleneck =====
        self.bottleneck = self.conv_block(512, 1024)
        self.film_bottleneck = FiLMLayer(1024, 256)

        # ===== U-Net Decoder =====
        self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = self.conv_block(1024, 512)

        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = self.conv_block(512, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = self.conv_block(256, 128)

        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = self.conv_block(128, 64)

        # ===== 输出层 =====
        self.out = nn.Conv2d(64, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

        self.pool = nn.MaxPool2d(2)

    def conv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, motion, scale_features):
        """
        Args:
            x: [B, 2, H, W] - start and end masks
            motion: [B, 3] - delta (x%, y%, theta%) 相对归一化
            scale_features: [B, 6] - 尺度特征
                [0]: log(object_size)
                [1]: log(distance)
                [2]: relative_motion
                [3-4]: motion_direction
                [5]: |delta_theta|
        """
        b, _, h, w = x.shape

        # 1. 编码尺度信息
        scale_embedding = self.scale_encoder(scale_features)  # [B, 256]

        # 2. 将 motion 参数广播到 spatial dimensions
        motion_map = motion.view(b, 3, 1, 1).expand(b, 3, h, w)

        # 3. 拼接输入
        x = torch.cat([x, motion_map], dim=1)  # [B, 5, H, W]

        # 4. Encoder with FiLM conditioning
        e1 = self.enc1(x)
        e1 = self.film1(e1, scale_embedding)  # ⭐ 根据尺度调制

        e2 = self.enc2(self.pool(e1))
        e2 = self.film2(e2, scale_embedding)

        e3 = self.enc3(self.pool(e2))
        e3 = self.film3(e3, scale_embedding)

        e4 = self.enc4(self.pool(e3))
        e4 = self.film4(e4, scale_embedding)

        # 5. Bottleneck
        b_out = self.bottleneck(self.pool(e4))
        b_out = self.film_bottleneck(b_out, scale_embedding)

        # 6. Decoder with skip connections
        d4 = self.up4(b_out)
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        # 7. 输出
        out = self.sigmoid(self.out(d1))

        return out


class CombinedLoss(nn.Module):
    """組合 loss：BCE + Dice Loss"""

    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.bce = nn.BCELoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def dice_loss(self, pred, target):
        smooth = 1e-5
        intersection = (pred * target).sum()
        union = pred.sum() + target.sum()
        dice = (2.0 * intersection + smooth) / (union + smooth)
        return 1.0 - dice

    def forward(self, pred, target):
        bce = self.bce(pred, target)
        dice = self.dice_loss(pred, target)
        return self.bce_weight * bce + self.dice_weight * dice


def calculate_iou(pred, target, threshold=0.5):
    """計算 IoU"""
    pred_binary = (pred > threshold).float()
    intersection = (pred_binary * target).sum()
    union = pred_binary.sum() + target.sum() - intersection
    iou = (intersection + 1e-6) / (union + 1e-6)
    return iou.item()


def train_epoch(model, dataloader, criterion, optimizer, device):
    """訓練一個 epoch"""
    model.train()
    total_loss = 0.0
    total_iou = 0.0

    pbar = tqdm(dataloader, desc='Training')
    for batch in pbar:
        inputs = batch['input'].to(device)
        motion = batch['motion'].to(device)
        scale_features = batch['scale_features'].to(device)  # ⭐ 新增
        targets = batch['target'].to(device)

        # Forward
        optimizer.zero_grad()
        outputs = model(inputs, motion, scale_features)
        loss = criterion(outputs, targets)

        # Backward
        loss.backward()
        optimizer.step()

        # 計算指標
        total_loss += loss.item()
        total_iou += calculate_iou(outputs, targets)

        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    avg_loss = total_loss / len(dataloader)
    avg_iou = total_iou / len(dataloader)

    return avg_loss, avg_iou


def validate(model, dataloader, criterion, device):
    """驗證"""
    model.eval()
    total_loss = 0.0
    total_iou = 0.0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Validating'):
            inputs = batch['input'].to(device)
            motion = batch['motion'].to(device)
            scale_features = batch['scale_features'].to(device)  # ⭐ 新增
            targets = batch['target'].to(device)

            outputs = model(inputs, motion, scale_features)
            loss = criterion(outputs, targets)

            total_loss += loss.item()
            total_iou += calculate_iou(outputs, targets)

    avg_loss = total_loss / len(dataloader)
    avg_iou = total_iou / len(dataloader)

    return avg_loss, avg_iou


def visualize_predictions(model, dataset, device, save_dir, n_samples=5):
    """視覺化預測結果"""
    model.eval()
    os.makedirs(save_dir, exist_ok=True)

    indices = np.random.choice(len(dataset), min(n_samples, len(dataset)), replace=False)

    with torch.no_grad():
        for i, idx in enumerate(indices):
            sample = dataset[idx]

            inputs = sample['input'].unsqueeze(0).to(device)
            motion = sample['motion'].unsqueeze(0).to(device)
            scale_features = sample['scale_features'].unsqueeze(0).to(device)
            target = sample['target'].squeeze().cpu().numpy()

            output = model(inputs, motion, scale_features).squeeze().cpu().numpy()

            # 視覺化
            fig, axes = plt.subplots(1, 4, figsize=(16, 4))

            axes[0].imshow(inputs[0, 0].cpu().numpy(), cmap='Blues', origin='lower')
            axes[0].set_title('Start Pose')
            axes[0].axis('off')

            axes[1].imshow(inputs[0, 1].cpu().numpy(), cmap='Greens', origin='lower')
            axes[1].set_title('End Pose')
            axes[1].axis('off')

            axes[2].imshow(target, cmap='Reds', origin='lower')
            axes[2].set_title('Ground Truth')
            axes[2].axis('off')

            axes[3].imshow(output, cmap='Reds', origin='lower')
            iou = calculate_iou(torch.FloatTensor(output).unsqueeze(0).unsqueeze(0),
                              torch.FloatTensor(target).unsqueeze(0).unsqueeze(0))
            axes[3].set_title(f'Prediction (IoU: {iou:.3f})')
            axes[3].axis('off')

            plt.tight_layout()
            plt.savefig(f'{save_dir}/prediction_{i:03d}.png', dpi=100, bbox_inches='tight')
            plt.close()


def plot_training_curves(history, save_path='training_curves.png'):
    """繪製訓練曲線"""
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

    # 標註最佳值
    best_val_iou_idx = np.argmax(history['val_iou'])
    best_val_iou = history['val_iou'][best_val_iou_idx]
    ax2.plot(best_val_iou_idx + 1, best_val_iou, 'g*', markersize=15,
             label=f'Best: {best_val_iou:.4f} @ Epoch {best_val_iou_idx + 1}')
    ax2.legend(fontsize=11)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def visualize_validation_samples(model, dataset, device, epoch, save_dir, n_samples=6):
    """每個 epoch 可視化驗證集樣本"""
    model.eval()
    os.makedirs(save_dir, exist_ok=True)

    indices = np.random.choice(len(dataset), min(n_samples, len(dataset)), replace=False)

    fig, axes = plt.subplots(n_samples, 4, figsize=(16, 4*n_samples))
    if n_samples == 1:
        axes = axes.reshape(1, -1)

    with torch.no_grad():
        for i, idx in enumerate(indices):
            sample = dataset[idx]

            inputs = sample['input'].unsqueeze(0).to(device)
            motion = sample['motion'].unsqueeze(0).to(device)
            scale_features = sample['scale_features'].unsqueeze(0).to(device)
            target = sample['target'].squeeze().cpu().numpy()

            output = model(inputs, motion, scale_features).squeeze().cpu().numpy()

            # 起點
            axes[i, 0].imshow(inputs[0, 0].cpu().numpy(), cmap='Blues', origin='lower')
            axes[i, 0].set_title('Start Pose')
            axes[i, 0].axis('off')

            # 終點
            motion_vec = motion.squeeze().cpu().numpy()
            axes[i, 1].imshow(inputs[0, 1].cpu().numpy(), cmap='Greens', origin='lower')
            axes[i, 1].set_title(f'End Pose\nΔ=({motion_vec[0]:.2f},{motion_vec[1]:.2f},{motion_vec[2]:.2f})')
            axes[i, 1].axis('off')

            # Ground Truth
            axes[i, 2].imshow(target, cmap='Reds', origin='lower', vmin=0, vmax=1)
            axes[i, 2].set_title('Ground Truth')
            axes[i, 2].axis('off')

            # 預測
            axes[i, 3].imshow(output, cmap='Reds', origin='lower', vmin=0, vmax=1)
            iou = calculate_iou(torch.FloatTensor(output).unsqueeze(0).unsqueeze(0),
                              torch.FloatTensor(target).unsqueeze(0).unsqueeze(0))
            axes[i, 3].set_title(f'Prediction\nIoU: {iou:.4f}')
            axes[i, 3].axis('off')

    plt.suptitle(f'Validation Samples - Epoch {epoch} (Edition 4)', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/val_samples_epoch_{epoch:03d}.png', dpi=120, bbox_inches='tight')
    plt.close()


def main():
    """主訓練流程"""

    # ===== 配置 =====
    DATA_DIR = 'dataset_ed4'  # Edition 4 資料集目錄
    BATCH_SIZE = 16
    LEARNING_RATE = 1e-4
    NUM_EPOCHS = 50
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    print("=" * 60)
    print("Edition 4: Scale-Aware Network Training")
    print("=" * 60)
    print(f"Data directory: {DATA_DIR}")
    print(f"Device: {DEVICE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Epochs: {NUM_EPOCHS}")
    print("=" * 60)

    # ===== 建立資料集 =====
    train_dataset = SweptAreaDataset(DATA_DIR, split='train')
    val_dataset = SweptAreaDataset(DATA_DIR, split='val')
    test_dataset = SweptAreaDataset(DATA_DIR, split='test')

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # ===== 建立模型 =====
    model = ScaleAwareSweptAreaNet(in_channels=2).to(DEVICE)

    # 計算參數量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel parameters: {total_params:,} (trainable: {trainable_params:,})")

    # ===== 損失函數和優化器 =====
    criterion = CombinedLoss(bce_weight=0.5, dice_weight=0.5)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    # ===== 訓練 =====
    best_val_iou = 0.0
    history = {'train_loss': [], 'train_iou': [], 'val_loss': [], 'val_iou': []}

    os.makedirs('training_visualizations_ed4', exist_ok=True)

    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}")
        print("-" * 60)

        # 訓練
        train_loss, train_iou = train_epoch(model, train_loader, criterion, optimizer, DEVICE)

        # 驗證
        val_loss, val_iou = validate(model, val_loader, criterion, DEVICE)

        # 調整學習率
        scheduler.step(val_loss)

        # 記錄
        history['train_loss'].append(train_loss)
        history['train_iou'].append(train_iou)
        history['val_loss'].append(val_loss)
        history['val_iou'].append(val_iou)

        print(f"Train - Loss: {train_loss:.4f}, IoU: {train_iou:.4f}")
        print(f"Val   - Loss: {val_loss:.4f}, IoU: {val_iou:.4f}")

        # 儲存最佳模型
        if val_iou > best_val_iou:
            best_val_iou = val_iou
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_iou': val_iou,
                'val_loss': val_loss,
                'edition': 4
            }, 'best_model_ed4.pth')
            print(f"✓ Saved best model (IoU: {val_iou:.4f})")

        # 視覺化
        plot_training_curves(history, save_path='training_visualizations_ed4/training_curves.png')
        visualize_validation_samples(model, val_dataset, DEVICE, epoch + 1,
                                    'training_visualizations_ed4', n_samples=6)

        print(f"✓ Saved visualizations to training_visualizations_ed4/")

    # ===== 測試 =====
    print("\n" + "=" * 60)
    print("Testing on test set...")
    print("=" * 60)

    checkpoint = torch.load('best_model_ed4.pth')
    model.load_state_dict(checkpoint['model_state_dict'])

    test_loss, test_iou = validate(model, test_loader, criterion, DEVICE)
    print(f"Test - Loss: {test_loss:.4f}, IoU: {test_iou:.4f}")

    # 視覺化測試結果
    visualize_predictions(model, test_dataset, DEVICE, 'test_predictions_ed4', n_samples=10)

    # 繪製最終訓練曲線
    plot_training_curves(history, save_path='final_training_curves_ed4.png')
    print("\n✓ Training complete! Edition 4 model saved as best_model_ed4.pth")


if __name__ == '__main__':
    main()
