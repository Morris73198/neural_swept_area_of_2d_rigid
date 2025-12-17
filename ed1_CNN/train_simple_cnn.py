"""
Simple CNN Architecture for Swept Area Prediction
用於對比實驗 - 證明純 CNN 缺乏空間保真度

架構特點：
- 純下採樣（無上採樣）
- 使用全連接層恢復空間維度
- 缺陷：嚴重丟失空間細節,邊界模糊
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
    """Swept Area 資料集"""

    def __init__(self, data_dir: str, split: str = 'train', train_ratio: float = 0.7):
        self.data_dir = data_dir
        self.samples_dir = os.path.join(data_dir, 'samples')

        with open(os.path.join(data_dir, 'config.json'), 'r') as f:
            self.config = json.load(f)

        all_samples = sorted([f for f in os.listdir(self.samples_dir) if f.endswith('.npz')])
        n_samples = len(all_samples)

        n_train = int(n_samples * train_ratio)
        n_val = int(n_samples * (1 - train_ratio) / 2)

        if split == 'train':
            self.samples = all_samples[:n_train]
        elif split == 'val':
            self.samples = all_samples[n_train:n_train + n_val]
        else:
            self.samples = all_samples[n_train + n_val:]

        print(f"{split.upper()} set: {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample_path = os.path.join(self.samples_dir, self.samples[idx])
        data = np.load(sample_path)

        start_mask = data['start_mask'].astype(np.float32)
        end_mask = data['end_mask'].astype(np.float32)
        start_pose = data['start_pose'].astype(np.float32)
        end_pose = data['end_pose'].astype(np.float32)

        delta_pose = end_pose - start_pose
        delta_pose[0] /= 350.0
        delta_pose[1] /= 350.0
        delta_pose[2] /= np.pi

        swept_mask = data['swept_mask'].astype(np.float32)

        input_tensor = torch.stack([
            torch.FloatTensor(start_mask),
            torch.FloatTensor(end_mask)
        ])

        motion_tensor = torch.FloatTensor(delta_pose)
        target_tensor = torch.FloatTensor(swept_mask).unsqueeze(0)

        return {
            'input': input_tensor,
            'motion': motion_tensor,
            'target': target_tensor
        }


class SimpleCNN(nn.Module):
    """
    簡單 CNN 架構 - 用於對比實驗

    缺陷：
    1. 純下採樣導致空間資訊嚴重壓縮
    2. 全連接層破壞空間結構
    3. 上採樣依賴簡單 reshape,無法恢復細節
    4. 參數量巨大（全連接層）
    """

    def __init__(self, in_channels=2, img_size=128):
        super().__init__()
        self.img_size = img_size

        # Encoder - 純下採樣
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels + 3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # 128 -> 64
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # 64 -> 32
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # 32 -> 16
        )

        self.conv4 = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # 16 -> 8
        )

        # 全連接層 - 破壞空間結構
        # 經過 4 次池化 (每次 /2)，最終大小是 img_size / 16
        final_size = img_size // 16  # 對於 128: 128/16 = 8
        fc_input_size = 512 * final_size * final_size
        fc_output_size = img_size * img_size

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(fc_input_size, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, fc_output_size),
            nn.Sigmoid()
        )

    def forward(self, x, motion):
        b, _, h, w = x.shape

        # 將 motion 參數廣播到 spatial dimensions
        motion_map = motion.view(b, 3, 1, 1).expand(b, 3, h, w)
        x = torch.cat([x, motion_map], dim=1)

        # 下採樣
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)

        # 全連接層重建
        x = self.fc(x)

        # Reshape 回圖像
        x = x.view(b, 1, self.img_size, self.img_size)

        return x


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
    model.train()
    total_loss = 0.0
    total_iou = 0.0

    pbar = tqdm(dataloader, desc='Training')
    for batch in pbar:
        inputs = batch['input'].to(device)
        motion = batch['motion'].to(device)
        targets = batch['target'].to(device)

        optimizer.zero_grad()
        outputs = model(inputs, motion)
        loss = criterion(outputs, targets)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_iou += calculate_iou(outputs, targets)

        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    return total_loss / len(dataloader), total_iou / len(dataloader)


def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_iou = 0.0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Validating'):
            inputs = batch['input'].to(device)
            motion = batch['motion'].to(device)
            targets = batch['target'].to(device)

            outputs = model(inputs, motion)
            loss = criterion(outputs, targets)

            total_loss += loss.item()
            total_iou += calculate_iou(outputs, targets)

    return total_loss / len(dataloader), total_iou / len(dataloader)


def visualize_validation_samples(model, dataset, device, epoch, save_dir, n_samples=6):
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
            target = sample['target'].squeeze().cpu().numpy()

            output = model(inputs, motion).squeeze().cpu().numpy()

            axes[i, 0].imshow(inputs[0, 0].cpu().numpy(), cmap='Blues', origin='lower')
            axes[i, 0].set_title('Start Pose')
            axes[i, 0].axis('off')

            motion_vec = motion.squeeze().cpu().numpy()
            axes[i, 1].imshow(inputs[0, 1].cpu().numpy(), cmap='Greens', origin='lower')
            axes[i, 1].set_title(f'End Pose\nΔ=({motion_vec[0]:.2f},{motion_vec[1]:.2f},{motion_vec[2]:.2f})')
            axes[i, 1].axis('off')

            axes[i, 2].imshow(target, cmap='Reds', origin='lower', vmin=0, vmax=1)
            axes[i, 2].set_title('Ground Truth')
            axes[i, 2].axis('off')

            axes[i, 3].imshow(output, cmap='Reds', origin='lower', vmin=0, vmax=1)
            iou = calculate_iou(torch.FloatTensor(output).unsqueeze(0).unsqueeze(0),
                              torch.FloatTensor(target).unsqueeze(0).unsqueeze(0))
            axes[i, 3].set_title(f'Prediction (CNN)\nIoU: {iou:.4f}')
            axes[i, 3].axis('off')

    plt.suptitle(f'SimpleCNN - Epoch {epoch}', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/val_samples_epoch_{epoch:03d}.png', dpi=120, bbox_inches='tight')
    plt.close()


def plot_training_curves(history, save_path='training_curves.png'):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history['train_loss']) + 1)

    ax1.plot(epochs, history['train_loss'], 'b-o', label='Train Loss', linewidth=2, markersize=4)
    ax1.plot(epochs, history['val_loss'], 'r-s', label='Val Loss', linewidth=2, markersize=4)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('SimpleCNN - Training Loss', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history['train_iou'], 'b-o', label='Train IoU', linewidth=2, markersize=4)
    ax2.plot(epochs, history['val_iou'], 'r-s', label='Val IoU', linewidth=2, markersize=4)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('IoU', fontsize=12)
    ax2.set_title('SimpleCNN - Training IoU', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    # 配置
    DATA_DIR = 'dataset_hard_100'  # 數據集在上一層目錄
    BATCH_SIZE = 8  # 較小 batch size（全連接層參數多）
    LEARNING_RATE = 1e-4
    NUM_EPOCHS = 50
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    print("=" * 60)
    print("SimpleCNN Training (Baseline Comparison)")
    print("=" * 60)
    print(f"Architecture: Pure CNN with FC layers")
    print(f"Dataset: {DATA_DIR}")
    print(f"Device: {DEVICE}")
    print("=" * 60)

    # 資料集
    train_dataset = SweptAreaDataset(DATA_DIR, split='train')
    val_dataset = SweptAreaDataset(DATA_DIR, split='val')
    test_dataset = SweptAreaDataset(DATA_DIR, split='test')

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # 模型 (圖像大小: 128x128，與數據集匹配)
    model = SimpleCNN(in_channels=2, img_size=128).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel parameters: {total_params:,} (trainable: {trainable_params:,})")

    criterion = CombinedLoss(bce_weight=0.5, dice_weight=0.5)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    # 訓練
    best_val_iou = 0.0
    history = {'train_loss': [], 'train_iou': [], 'val_loss': [], 'val_iou': []}
    os.makedirs('training_visualizations', exist_ok=True)

    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}")
        print("-" * 60)

        train_loss, train_iou = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_iou = validate(model, val_loader, criterion, DEVICE)

        scheduler.step(val_loss)

        history['train_loss'].append(train_loss)
        history['train_iou'].append(train_iou)
        history['val_loss'].append(val_loss)
        history['val_iou'].append(val_iou)

        print(f"Train - Loss: {train_loss:.4f}, IoU: {train_iou:.4f}")
        print(f"Val   - Loss: {val_loss:.4f}, IoU: {val_iou:.4f}")

        if val_iou > best_val_iou:
            best_val_iou = val_iou
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_iou': val_iou,
                'val_loss': val_loss,
                'architecture': 'SimpleCNN'
            }, 'best_model_cnn.pth')
            print(f"✓ Saved best model (IoU: {val_iou:.4f})")

        plot_training_curves(history, save_path='training_visualizations/training_curves.png')
        visualize_validation_samples(model, val_dataset, DEVICE, epoch + 1,
                                    'training_visualizations', n_samples=6)

    # 測試
    print("\n" + "=" * 60)
    print("Testing...")
    print("=" * 60)

    checkpoint = torch.load('best_model_cnn.pth')
    model.load_state_dict(checkpoint['model_state_dict'])

    test_loss, test_iou = validate(model, test_loader, criterion, DEVICE)
    print(f"Test - Loss: {test_loss:.4f}, IoU: {test_iou:.4f}")

    # 保存最終結果
    results = {
        'architecture': 'SimpleCNN',
        'best_val_iou': best_val_iou,
        'test_iou': test_iou,
        'test_loss': test_loss,
        'total_params': total_params,
        'history': history
    }

    import pickle
    with open('results_cnn.pkl', 'wb') as f:
        pickle.dump(results, f)

    plot_training_curves(history, save_path='final_training_curves_cnn.png')
    print("\n✓ Training complete!")


if __name__ == '__main__':
    main()