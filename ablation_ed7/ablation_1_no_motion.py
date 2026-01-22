"""
消融實驗 1: Motion Encoding 的影響
Ablation Study 1: Impact of Motion Encoding

比較對象:
- Ed7 (baseline): U-Net + Early Motion Fusion + Dynamic Scaling
- Ed6 (ablation): U-Net + NO Motion + Dynamic Scaling

注意: Ed6 已經存在，此腳本只是為了方便比較和記錄
實際訓練請使用 edition6/train_swept_area_net_ed6.py

結論預期:
- 如果 Ed7 >> Ed6: Motion encoding 非常重要
- 如果 Ed7 ≈ Ed6: 網絡可以從視覺線索推斷運動
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
from tqdm import tqdm
import matplotlib.pyplot as plt


class SweptAreaDataset(Dataset):
    """數據集（與 Edition 7 相同）"""

    def __init__(self, data_dir: str, use_motion: bool = True):
        self.data_dir = data_dir
        self.use_motion = use_motion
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

        input_tensor = torch.stack([
            torch.FloatTensor(start_mask),
            torch.FloatTensor(end_mask)
        ])  # [2, H, W]

        target_tensor = torch.FloatTensor(swept_mask).unsqueeze(0)  # [1, H, W]

        result = {
            'input': input_tensor,
            'target': target_tensor
        }

        if self.use_motion:
            delta_pose = data['delta_pose']
            result['motion'] = torch.FloatTensor(delta_pose)  # [3]

        return result


class SimpleUNetNoMotion(nn.Module):
    """
    消融實驗 1: 無 Motion Encoding 的 U-Net

    與 Ed7 的區別：
    - 沒有 motion 輸入
    - enc1 輸入通道是 2（而非 5）
    """

    def __init__(self, in_channels=2):
        super().__init__()

        # Encoder（無 motion concat，所以輸入是 2 通道）
        self.enc1 = self._make_encoder_block(in_channels, 32)
        self.enc2 = self._make_encoder_block(32, 64)
        self.enc3 = self._make_encoder_block(64, 128)
        self.enc4 = self._make_encoder_block(128, 256)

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

    def forward(self, x):
        """
        Args:
            x: [B, 2, H, W] - start and end masks (NO motion)

        Returns:
            output: [B, 1, H, W] - predicted swept area
        """
        # Encoder
        e1 = self.enc1(x)
        p1 = self.pool(e1)

        e2 = self.enc2(p1)
        p2 = self.pool(e2)

        e3 = self.enc3(p2)
        p3 = self.pool(e3)

        e4 = self.enc4(p3)
        p4 = self.pool(e4)

        # Bottleneck
        b = self.bottleneck(p4)

        # Decoder
        u4 = self.upsample(b)
        d4 = self.dec4(torch.cat([u4, e4], dim=1))

        u3 = self.upsample(d4)
        d3 = self.dec3(torch.cat([u3, e3], dim=1))

        u2 = self.upsample(d3)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))

        u1 = self.upsample(d2)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))

        # Output
        output = torch.sigmoid(self.out_conv(d1))

        return output


def calculate_iou(pred, target, threshold=0.5):
    """計算 IoU"""
    pred_binary = (pred > threshold).float()
    target_binary = target

    intersection = (pred_binary * target_binary).sum()
    union = pred_binary.sum() + target_binary.sum() - intersection

    iou = (intersection + 1e-6) / (union + 1e-6)
    return iou.item()


def train_epoch(model, dataloader, criterion, optimizer, device):
    """訓練一個 epoch"""
    model.train()
    total_loss = 0
    total_iou = 0

    for batch in tqdm(dataloader, desc="Training", leave=False):
        inputs = batch['input'].to(device)
        targets = batch['target'].to(device)

        optimizer.zero_grad()

        # Forward（無 motion）
        outputs = model(inputs)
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
    """驗證"""
    model.eval()
    total_loss = 0
    total_iou = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating", leave=False):
            inputs = batch['input'].to(device)
            targets = batch['target'].to(device)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            total_loss += loss.item()
            total_iou += calculate_iou(outputs, targets)

    avg_loss = total_loss / len(dataloader)
    avg_iou = total_iou / len(dataloader)

    return avg_loss, avg_iou


def main():
    """主訓練循環"""
    print("\n" + "="*60)
    print("消融實驗 1: Motion Encoding 的影響")
    print("Ablation 1: No Motion Encoding")
    print("="*60)
    print("與 Ed7 相比：移除 motion 輸入")
    print("注意：此腳本與 edition6/train_swept_area_net_ed6.py 功能相同")
    print("="*60 + "\n")

    # 配置
    script_dir = os.path.dirname(os.path.abspath(__file__))
    possible_paths = [
        os.path.join(script_dir, '../dataset_ed5'),
        '/home/morris/swept/dataset_ed5',
        'dataset_ed5',
    ]
    DATA_DIR = None
    for p in possible_paths:
        if os.path.exists(p):
            DATA_DIR = p
            break
    if DATA_DIR is None:
        raise FileNotFoundError(f"Cannot find dataset_ed5 in: {possible_paths}")

    BATCH_SIZE = 32
    EPOCHS = 100
    LEARNING_RATE = 1e-3
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"Device: {DEVICE}")
    print(f"Data directory: {DATA_DIR}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Epochs: {EPOCHS}")
    print("Motion input: DISABLED (ablation)")
    print()

    # 數據集
    print("Loading dataset...")
    dataset = SweptAreaDataset(DATA_DIR, use_motion=False)
    print(f"Total samples: {len(dataset)}")

    # 分割訓練/驗證集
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
    print("Creating model (No Motion)...")
    model = SimpleUNetNoMotion(in_channels=2).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}\n")

    # 損失和優化器
    criterion = nn.BCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5
    )

    # 訓練
    best_val_iou = 0
    history = {'train_loss': [], 'train_iou': [], 'val_loss': [], 'val_iou': []}

    os.makedirs('models_ablation1_no_motion', exist_ok=True)

    print("="*60)
    print("Starting training...")
    print("="*60 + "\n")

    for epoch in range(EPOCHS):
        print(f"Epoch {epoch+1}/{EPOCHS}")

        train_loss, train_iou = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_iou = validate(model, val_loader, criterion, DEVICE)

        history['train_loss'].append(train_loss)
        history['train_iou'].append(train_iou)
        history['val_loss'].append(val_loss)
        history['val_iou'].append(val_iou)

        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_iou)
        new_lr = optimizer.param_groups[0]['lr']

        print(f"  Train Loss: {train_loss:.4f}, Train IoU: {train_iou:.4f}")
        print(f"  Val Loss: {val_loss:.4f}, Val IoU: {val_iou:.4f}")

        if val_iou > best_val_iou:
            best_val_iou = val_iou
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_iou': val_iou,
                'ablation': 'Ablation 1 - No Motion Encoding'
            }, 'best_model_ablation1_no_motion.pth')
            print(f"  * New best model! (IoU: {val_iou:.4f})")

        print()

    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    print(f"Best validation IoU: {best_val_iou:.4f}")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()
