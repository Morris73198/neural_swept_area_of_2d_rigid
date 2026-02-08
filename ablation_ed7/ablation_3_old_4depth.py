"""
消融實驗 3: Network Depth 的影響
Ablation Study 3: Impact of Network Depth

比較對象:
- Ed7 (baseline): 4 encoder blocks (32→64→128→256)
- Shallow: 2 encoder blocks (64→128)
- Medium-Shallow: 3 encoder blocks (32→64→128)
- Deep: 5 encoder blocks (32→64→128→256→512)

實驗設計:
1. 使用與 Ed7 相同的數據集（dataset_ed5）
2. 使用與 Ed7 相同的 Early Motion Fusion
3. 只改變網絡深度

預期結論:
- 如果 Shallow < Ed7: 深度帶來的特徵提取能力重要
- 如果 Deep > Ed7: 更深的網絡有助於學習複雜模式
- 如果 Ed7 ≈ Deep: 4 層已足夠，更深只增加計算成本
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
from tqdm import tqdm
import argparse


class SweptAreaDataset(Dataset):
    """數據集（與 Edition 7 相同）"""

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


class SimpleUNetShallow(nn.Module):
    """
    淺層 U-Net: 2 encoder blocks

    與 Ed7 (4 blocks) 相比：
    - 更少的參數
    - 更快的推理速度
    - 可能無法捕捉複雜的空間關係
    """

    def __init__(self, in_channels=2):
        super().__init__()

        # 只有 2 個 encoder blocks
        self.enc1 = self._make_encoder_block(in_channels + 3, 64)   # 5 -> 64
        self.enc2 = self._make_encoder_block(64, 128)               # 64 -> 128

        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU()
        )

        # Decoder
        self.dec2 = self._make_decoder_block(256 + 128, 128)
        self.dec1 = self._make_decoder_block(128 + 64, 64)

        # Output
        self.out_conv = nn.Conv2d(64, 1, 1)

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
        b, _, h, w = x.shape

        # Early Motion Fusion
        motion_map = motion.view(b, 3, 1, 1).expand(b, 3, h, w)
        x = torch.cat([x, motion_map], dim=1)

        # Encoder (只有 2 層)
        e1 = self.enc1(x)      # [B, 64, 128, 128]
        p1 = self.pool(e1)     # [B, 64, 64, 64]

        e2 = self.enc2(p1)     # [B, 128, 64, 64]
        p2 = self.pool(e2)     # [B, 128, 32, 32]

        # Bottleneck
        b = self.bottleneck(p2)  # [B, 256, 32, 32]

        # Decoder
        u2 = self.upsample(b)    # [B, 256, 64, 64]
        d2 = self.dec2(torch.cat([u2, e2], dim=1))  # [B, 128, 64, 64]

        u1 = self.upsample(d2)   # [B, 128, 128, 128]
        d1 = self.dec1(torch.cat([u1, e1], dim=1))  # [B, 64, 128, 128]

        output = torch.sigmoid(self.out_conv(d1))

        return output


class SimpleUNetMediumShallow(nn.Module):
    """
    中淺層 U-Net: 3 encoder blocks

    與 Ed7 (4 blocks) 相比：
    - 較少的參數
    - 介於 Shallow 和 Medium 之間
    - 用於測試 3 層是否足夠
    """

    def __init__(self, in_channels=2):
        super().__init__()

        # 3 個 encoder blocks
        self.enc1 = self._make_encoder_block(in_channels + 3, 32)   # 5 -> 32
        self.enc2 = self._make_encoder_block(32, 64)                # 32 -> 64
        self.enc3 = self._make_encoder_block(64, 128)               # 64 -> 128

        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU()
        )

        # Decoder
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
        b, _, h, w = x.shape

        # Early Motion Fusion
        motion_map = motion.view(b, 3, 1, 1).expand(b, 3, h, w)
        x = torch.cat([x, motion_map], dim=1)

        # Encoder (3 層)
        e1 = self.enc1(x)      # [B, 32, 128, 128]
        p1 = self.pool(e1)     # [B, 32, 64, 64]

        e2 = self.enc2(p1)     # [B, 64, 64, 64]
        p2 = self.pool(e2)     # [B, 64, 32, 32]

        e3 = self.enc3(p2)     # [B, 128, 32, 32]
        p3 = self.pool(e3)     # [B, 128, 16, 16]

        # Bottleneck
        b = self.bottleneck(p3)  # [B, 256, 16, 16]

        # Decoder
        u3 = self.upsample(b)    # [B, 256, 32, 32]
        d3 = self.dec3(torch.cat([u3, e3], dim=1))  # [B, 128, 32, 32]

        u2 = self.upsample(d3)   # [B, 128, 64, 64]
        d2 = self.dec2(torch.cat([u2, e2], dim=1))  # [B, 64, 64, 64]

        u1 = self.upsample(d2)   # [B, 64, 128, 128]
        d1 = self.dec1(torch.cat([u1, e1], dim=1))  # [B, 32, 128, 128]

        output = torch.sigmoid(self.out_conv(d1))

        return output


class SimpleUNetMedium(nn.Module):
    """
    中等深度 U-Net: 4 encoder blocks (與 Ed7 相同，作為對照)

    這是 Ed7 的標準架構
    """

    def __init__(self, in_channels=2):
        super().__init__()

        self.enc1 = self._make_encoder_block(in_channels + 3, 32)
        self.enc2 = self._make_encoder_block(32, 64)
        self.enc3 = self._make_encoder_block(64, 128)
        self.enc4 = self._make_encoder_block(128, 256)

        self.bottleneck = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU()
        )

        self.dec4 = self._make_decoder_block(512 + 256, 256)
        self.dec3 = self._make_decoder_block(256 + 128, 128)
        self.dec2 = self._make_decoder_block(128 + 64, 64)
        self.dec1 = self._make_decoder_block(64 + 32, 32)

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
        b, _, h, w = x.shape

        motion_map = motion.view(b, 3, 1, 1).expand(b, 3, h, w)
        x = torch.cat([x, motion_map], dim=1)

        e1 = self.enc1(x)
        p1 = self.pool(e1)

        e2 = self.enc2(p1)
        p2 = self.pool(e2)

        e3 = self.enc3(p2)
        p3 = self.pool(e3)

        e4 = self.enc4(p3)
        p4 = self.pool(e4)

        b = self.bottleneck(p4)

        u4 = self.upsample(b)
        d4 = self.dec4(torch.cat([u4, e4], dim=1))

        u3 = self.upsample(d4)
        d3 = self.dec3(torch.cat([u3, e3], dim=1))

        u2 = self.upsample(d3)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))

        u1 = self.upsample(d2)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))

        output = torch.sigmoid(self.out_conv(d1))

        return output


class SimpleUNetDeep(nn.Module):
    """
    深層 U-Net: 5 encoder blocks

    與 Ed7 (4 blocks) 相比：
    - 更多的參數
    - 更大的感受野
    - 可能捕捉更複雜的空間關係
    - 但可能過擬合或訓練更慢

    注意：128x128 圖像經過 5 次池化後為 4x4
    """

    def __init__(self, in_channels=2):
        super().__init__()

        # 5 個 encoder blocks
        self.enc1 = self._make_encoder_block(in_channels + 3, 32)   # 128 -> 128
        self.enc2 = self._make_encoder_block(32, 64)                # 64 -> 64
        self.enc3 = self._make_encoder_block(64, 128)               # 32 -> 32
        self.enc4 = self._make_encoder_block(128, 256)              # 16 -> 16
        self.enc5 = self._make_encoder_block(256, 512)              # 8 -> 8

        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(512, 1024, 3, padding=1),
            nn.BatchNorm2d(1024),
            nn.ReLU(),
            nn.Conv2d(1024, 1024, 3, padding=1),
            nn.BatchNorm2d(1024),
            nn.ReLU()
        )

        # Decoder
        self.dec5 = self._make_decoder_block(1024 + 512, 512)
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
        b, _, h, w = x.shape

        # Early Motion Fusion
        motion_map = motion.view(b, 3, 1, 1).expand(b, 3, h, w)
        x = torch.cat([x, motion_map], dim=1)

        # Encoder (5 層)
        e1 = self.enc1(x)       # [B, 32, 128, 128]
        p1 = self.pool(e1)      # [B, 32, 64, 64]

        e2 = self.enc2(p1)      # [B, 64, 64, 64]
        p2 = self.pool(e2)      # [B, 64, 32, 32]

        e3 = self.enc3(p2)      # [B, 128, 32, 32]
        p3 = self.pool(e3)      # [B, 128, 16, 16]

        e4 = self.enc4(p3)      # [B, 256, 16, 16]
        p4 = self.pool(e4)      # [B, 256, 8, 8]

        e5 = self.enc5(p4)      # [B, 512, 8, 8]
        p5 = self.pool(e5)      # [B, 512, 4, 4]

        # Bottleneck
        b = self.bottleneck(p5)  # [B, 1024, 4, 4]

        # Decoder
        u5 = self.upsample(b)    # [B, 1024, 8, 8]
        d5 = self.dec5(torch.cat([u5, e5], dim=1))  # [B, 512, 8, 8]

        u4 = self.upsample(d5)   # [B, 512, 16, 16]
        d4 = self.dec4(torch.cat([u4, e4], dim=1))  # [B, 256, 16, 16]

        u3 = self.upsample(d4)   # [B, 256, 32, 32]
        d3 = self.dec3(torch.cat([u3, e3], dim=1))  # [B, 128, 32, 32]

        u2 = self.upsample(d3)   # [B, 128, 64, 64]
        d2 = self.dec2(torch.cat([u2, e2], dim=1))  # [B, 64, 64, 64]

        u1 = self.upsample(d2)   # [B, 64, 128, 128]
        d1 = self.dec1(torch.cat([u1, e1], dim=1))  # [B, 32, 128, 128]

        output = torch.sigmoid(self.out_conv(d1))

        return output


def get_model(depth: str):
    """根據深度獲取模型"""
    if depth == 'shallow':
        return SimpleUNetShallow(in_channels=2)
    elif depth == 'medium_shallow':
        return SimpleUNetMediumShallow(in_channels=2)
    elif depth == 'medium':
        return SimpleUNetMedium(in_channels=2)
    elif depth == 'deep':
        return SimpleUNetDeep(in_channels=2)
    else:
        raise ValueError(f"Unknown depth: {depth}")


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
        motion = batch['motion'].to(device)
        targets = batch['target'].to(device)

        optimizer.zero_grad()

        outputs = model(inputs, motion)
        loss = criterion(outputs, targets)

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
            motion = batch['motion'].to(device)
            targets = batch['target'].to(device)

            outputs = model(inputs, motion)
            loss = criterion(outputs, targets)

            total_loss += loss.item()
            total_iou += calculate_iou(outputs, targets)

    avg_loss = total_loss / len(dataloader)
    avg_iou = total_iou / len(dataloader)

    return avg_loss, avg_iou


def main():
    """主程序"""
    parser = argparse.ArgumentParser(description='Ablation 3: Network Depth')
    parser.add_argument('--depth', type=str, choices=['shallow', 'medium_shallow', 'medium', 'deep'], required=True,
                       help='Network depth: shallow (2 blocks), medium_shallow (3 blocks), medium (4 blocks, same as Ed7), deep (5 blocks)')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    args = parser.parse_args()

    print("\n" + "="*60)
    print("消融實驗 3: Network Depth 的影響")
    print(f"Ablation 3: Network Depth = {args.depth}")
    print("="*60)

    depth_info = {
        'shallow': '2 encoder blocks (64→128)',
        'medium_shallow': '3 encoder blocks (32→64→128)',
        'medium': '4 encoder blocks (32→64→128→256) [Ed7 baseline]',
        'deep': '5 encoder blocks (32→64→128→256→512)'
    }
    print(f"Architecture: {depth_info[args.depth]}")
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
    EPOCHS = args.epochs
    LEARNING_RATE = 1e-3
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"Device: {DEVICE}")
    print(f"Data directory: {DATA_DIR}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Epochs: {EPOCHS}")
    print()

    # 數據集
    dataset = SweptAreaDataset(DATA_DIR)
    print(f"Total samples: {len(dataset)}")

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
    print(f"Creating {args.depth} model...")
    model = get_model(args.depth).to(DEVICE)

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

    model_dir = os.path.join(script_dir, f'models_ablation3_{args.depth}')
    os.makedirs(model_dir, exist_ok=True)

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

        scheduler.step(val_iou)

        print(f"  Train Loss: {train_loss:.4f}, Train IoU: {train_iou:.4f}")
        print(f"  Val Loss: {val_loss:.4f}, Val IoU: {val_iou:.4f}")

        if val_iou > best_val_iou:
            best_val_iou = val_iou
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_iou': val_iou,
                'depth': args.depth,
                'total_params': total_params,
                'ablation': f'Ablation 3 - Network Depth ({args.depth})'
            }, os.path.join(script_dir, f'best_model_ablation3_{args.depth}.pth'))
            print(f"  * New best model! (IoU: {val_iou:.4f})")

        print()

    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    print(f"Network depth: {args.depth}")
    print(f"Total parameters: {total_params:,}")
    print(f"Best validation IoU: {best_val_iou:.4f}")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()
