"""
消融實驗 3: Network Depth 的影響
Ablation Study 3: Impact of Network Depth

基於 Ed7 架構，只改變網絡深度：
- Ed7 Baseline: 4 encoder blocks (32→64→128→256)
- Shallow: 2 encoder blocks (64→128)
- Deep: 5 encoder blocks (32→64→128→256→512)

注意：
- Ablation 1 (Motion): 比較 Ed7 vs Ed6
- Ablation 2 (Dynamic Scaling): 比較 Ed7 vs Ed1
- Ablation 3 (Depth): 本腳本
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
from tqdm import tqdm
from datetime import datetime
import matplotlib.pyplot as plt

# 設置隨機種子
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True

# 共用設定
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 1e-3
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class SweptAreaDataset(Dataset):
    """數據集（與 Ed7 相同）"""
    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.samples = [f for f in os.listdir(data_dir) if f.startswith('sample_') and f.endswith('.npz')]
        self.samples.sort()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        data = np.load(os.path.join(self.data_dir, self.samples[idx]))
        input_tensor = torch.stack([
            torch.FloatTensor(data['start_mask']),
            torch.FloatTensor(data['end_mask'])
        ])
        return {
            'input': input_tensor,
            'motion': torch.FloatTensor(data['delta_pose']),
            'target': torch.FloatTensor(data['swept_mask']).unsqueeze(0)
        }


def make_encoder_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(),
        nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU()
    )

def make_decoder_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(),
        nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU()
    )


class UNetEd7(nn.Module):
    """Ed7 Baseline: 4 encoder blocks"""
    def __init__(self):
        super().__init__()
        self.enc1 = make_encoder_block(5, 32)
        self.enc2 = make_encoder_block(32, 64)
        self.enc3 = make_encoder_block(64, 128)
        self.enc4 = make_encoder_block(128, 256)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU()
        )
        self.dec4 = make_decoder_block(512 + 256, 256)
        self.dec3 = make_decoder_block(256 + 128, 128)
        self.dec2 = make_decoder_block(128 + 64, 64)
        self.dec1 = make_decoder_block(64 + 32, 32)
        self.out_conv = nn.Conv2d(32, 1, 1)
        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

    def forward(self, x, motion):
        b, _, h, w = x.shape
        x = torch.cat([x, motion.view(b, 3, 1, 1).expand(b, 3, h, w)], dim=1)
        e1 = self.enc1(x); p1 = self.pool(e1)
        e2 = self.enc2(p1); p2 = self.pool(e2)
        e3 = self.enc3(p2); p3 = self.pool(e3)
        e4 = self.enc4(p3); p4 = self.pool(e4)
        b = self.bottleneck(p4)
        d4 = self.dec4(torch.cat([self.up(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up(d2), e1], dim=1))
        return torch.sigmoid(self.out_conv(d1))


class UNetShallow(nn.Module):
    """Shallow: 2 encoder blocks"""
    def __init__(self):
        super().__init__()
        self.enc1 = make_encoder_block(5, 64)
        self.enc2 = make_encoder_block(64, 128)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU()
        )
        self.dec2 = make_decoder_block(256 + 128, 128)
        self.dec1 = make_decoder_block(128 + 64, 64)
        self.out_conv = nn.Conv2d(64, 1, 1)
        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

    def forward(self, x, motion):
        b, _, h, w = x.shape
        x = torch.cat([x, motion.view(b, 3, 1, 1).expand(b, 3, h, w)], dim=1)
        e1 = self.enc1(x); p1 = self.pool(e1)
        e2 = self.enc2(p1); p2 = self.pool(e2)
        b = self.bottleneck(p2)
        d2 = self.dec2(torch.cat([self.up(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up(d2), e1], dim=1))
        return torch.sigmoid(self.out_conv(d1))


class UNetDeep(nn.Module):
    """Deep: 5 encoder blocks"""
    def __init__(self):
        super().__init__()
        self.enc1 = make_encoder_block(5, 32)
        self.enc2 = make_encoder_block(32, 64)
        self.enc3 = make_encoder_block(64, 128)
        self.enc4 = make_encoder_block(128, 256)
        self.enc5 = make_encoder_block(256, 512)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(512, 1024, 3, padding=1), nn.BatchNorm2d(1024), nn.ReLU(),
            nn.Conv2d(1024, 1024, 3, padding=1), nn.BatchNorm2d(1024), nn.ReLU()
        )
        self.dec5 = make_decoder_block(1024 + 512, 512)
        self.dec4 = make_decoder_block(512 + 256, 256)
        self.dec3 = make_decoder_block(256 + 128, 128)
        self.dec2 = make_decoder_block(128 + 64, 64)
        self.dec1 = make_decoder_block(64 + 32, 32)
        self.out_conv = nn.Conv2d(32, 1, 1)
        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

    def forward(self, x, motion):
        b, _, h, w = x.shape
        x = torch.cat([x, motion.view(b, 3, 1, 1).expand(b, 3, h, w)], dim=1)
        e1 = self.enc1(x); p1 = self.pool(e1)
        e2 = self.enc2(p1); p2 = self.pool(e2)
        e3 = self.enc3(p2); p3 = self.pool(e3)
        e4 = self.enc4(p3); p4 = self.pool(e4)
        e5 = self.enc5(p4); p5 = self.pool(e5)
        b = self.bottleneck(p5)
        d5 = self.dec5(torch.cat([self.up(b), e5], dim=1))
        d4 = self.dec4(torch.cat([self.up(d5), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up(d2), e1], dim=1))
        return torch.sigmoid(self.out_conv(d1))


def calculate_iou(pred, target, threshold=0.5):
    pred_binary = (pred > threshold).float()
    intersection = (pred_binary * target).sum()
    union = pred_binary.sum() + target.sum() - intersection
    return ((intersection + 1e-6) / (union + 1e-6)).item()


def train_model(model, train_loader, val_loader, model_name):
    """訓練模型並返回歷史記錄"""
    print(f"\n{'='*60}")
    print(f"Training: {model_name}")
    print(f"{'='*60}")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {total_params:,}")

    criterion = nn.BCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

    best_val_iou = 0
    history = {'train_loss': [], 'val_loss': [], 'train_iou': [], 'val_iou': []}

    for epoch in range(EPOCHS):
        # Training
        model.train()
        train_loss, train_iou = 0, 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}", leave=False):
            inputs = batch['input'].to(DEVICE)
            motion = batch['motion'].to(DEVICE)
            targets = batch['target'].to(DEVICE)

            optimizer.zero_grad()
            outputs = model(inputs, motion)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_iou += calculate_iou(outputs, targets)

        train_loss /= len(train_loader)
        train_iou /= len(train_loader)

        # Validation
        model.eval()
        val_loss, val_iou = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                inputs = batch['input'].to(DEVICE)
                motion = batch['motion'].to(DEVICE)
                targets = batch['target'].to(DEVICE)
                outputs = model(inputs, motion)
                val_loss += criterion(outputs, targets).item()
                val_iou += calculate_iou(outputs, targets)

        val_loss /= len(val_loader)
        val_iou /= len(val_loader)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_iou'].append(train_iou)
        history['val_iou'].append(val_iou)

        scheduler.step(val_iou)

        if (epoch + 1) % 10 == 0 or val_iou > best_val_iou:
            status = " *BEST*" if val_iou > best_val_iou else ""
            print(f"Epoch {epoch+1:3d}: Loss={train_loss:.4f}/{val_loss:.4f}, IoU={train_iou:.4f}/{val_iou:.4f}{status}")

        if val_iou > best_val_iou:
            best_val_iou = val_iou
            torch.save({
                'model_state_dict': model.state_dict(),
                'val_iou': val_iou,
                'epoch': epoch,
                'model_name': model_name,
                'total_params': total_params,
                'history': history
            }, f'best_model_{model_name}.pth')

    print(f"Best Val IoU: {best_val_iou:.4f}")
    return best_val_iou, total_params, history


def plot_comparison(all_histories, results):
    """繪製比較圖"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    colors = {'Ed7 (4 blocks)': '#1f77b4', 'Shallow (2 blocks)': '#ff7f0e', 'Deep (5 blocks)': '#2ca02c'}

    # Train Loss
    ax = axes[0, 0]
    for name, hist in all_histories.items():
        ax.plot(hist['train_loss'], color=colors[name], label=name, linewidth=2)
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
    ax.set_title('Training Loss', fontweight='bold')
    ax.legend(); ax.grid(True, alpha=0.3)

    # Val Loss
    ax = axes[0, 1]
    for name, hist in all_histories.items():
        ax.plot(hist['val_loss'], color=colors[name], label=name, linewidth=2)
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
    ax.set_title('Validation Loss', fontweight='bold')
    ax.legend(); ax.grid(True, alpha=0.3)

    # Train IoU
    ax = axes[1, 0]
    for name, hist in all_histories.items():
        ax.plot(hist['train_iou'], color=colors[name], label=name, linewidth=2)
    ax.set_xlabel('Epoch'); ax.set_ylabel('IoU')
    ax.set_title('Training IoU', fontweight='bold')
    ax.legend(); ax.grid(True, alpha=0.3)

    # Val IoU
    ax = axes[1, 1]
    for name, hist in all_histories.items():
        epochs = range(1, len(hist['val_iou']) + 1)
        ax.plot(epochs, hist['val_iou'], color=colors[name], label=name, linewidth=2)
        best_idx = np.argmax(hist['val_iou'])
        ax.plot(best_idx + 1, hist['val_iou'][best_idx], '*', color=colors[name], markersize=15)
    ax.set_xlabel('Epoch'); ax.set_ylabel('IoU')
    ax.set_title('Validation IoU', fontweight='bold')
    ax.legend(); ax.grid(True, alpha=0.3)

    plt.suptitle('Ablation 3: Network Depth Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('ablation3_depth_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()

    # 單獨繪製各模型曲線
    for name, hist in all_histories.items():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        epochs = range(1, len(hist['train_loss']) + 1)

        ax1.plot(epochs, hist['train_loss'], 'b-', label='Train')
        ax1.plot(epochs, hist['val_loss'], 'r-', label='Val')
        ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss')
        ax1.set_title(f'{name} - Loss'); ax1.legend(); ax1.grid(True, alpha=0.3)

        ax2.plot(epochs, hist['train_iou'], 'b-', label='Train')
        ax2.plot(epochs, hist['val_iou'], 'r-', label='Val')
        best_idx = np.argmax(hist['val_iou'])
        ax2.plot(best_idx + 1, hist['val_iou'][best_idx], 'g*', markersize=15,
                 label=f'Best: {hist["val_iou"][best_idx]:.4f}')
        ax2.set_xlabel('Epoch'); ax2.set_ylabel('IoU')
        ax2.set_title(f'{name} - IoU'); ax2.legend(); ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        safe_name = name.replace(' ', '_').replace('(', '').replace(')', '')
        plt.savefig(f'training_curves_{safe_name}.png', dpi=150)
        plt.close()

    print(f"\nPlots saved:")
    print(f"  - ablation3_depth_comparison.png (綜合比較)")
    print(f"  - training_curves_*.png (個別曲線)")


def main():
    print("\n" + "#"*60)
    print("#  Ablation 3: Network Depth 消融實驗")
    print(f"#  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("#"*60)

    print(f"\nDevice: {DEVICE}")
    print(f"Epochs: {EPOCHS}, Batch: {BATCH_SIZE}, LR: {LEARNING_RATE}")
    print(f"Seed: {SEED}")

    # 數據集
    script_dir = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(script_dir, '../dataset_ed5')
    if not os.path.exists(DATA_DIR):
        DATA_DIR = '/home/morris/swept/dataset_ed5'

    print(f"Dataset: {DATA_DIR}")

    dataset = SweptAreaDataset(DATA_DIR)
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size

    torch.manual_seed(SEED)
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    print(f"Train: {train_size}, Val: {val_size}")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    results = {}
    all_histories = {}

    # Ed7 Baseline (4 blocks)
    torch.manual_seed(SEED)
    model = UNetEd7().to(DEVICE)
    iou, params, hist = train_model(model, train_loader, val_loader, "ed7_4blocks")
    results['Ed7 (4 blocks)'] = {'iou': iou, 'params': params}
    all_histories['Ed7 (4 blocks)'] = hist

    # Shallow (2 blocks)
    torch.manual_seed(SEED)
    model = UNetShallow().to(DEVICE)
    iou, params, hist = train_model(model, train_loader, val_loader, "shallow_2blocks")
    results['Shallow (2 blocks)'] = {'iou': iou, 'params': params}
    all_histories['Shallow (2 blocks)'] = hist

    # Deep (5 blocks)
    torch.manual_seed(SEED)
    model = UNetDeep().to(DEVICE)
    iou, params, hist = train_model(model, train_loader, val_loader, "deep_5blocks")
    results['Deep (5 blocks)'] = {'iou': iou, 'params': params}
    all_histories['Deep (5 blocks)'] = hist

    # 繪圖
    plot_comparison(all_histories, results)

    # 結果摘要
    print("\n" + "="*60)
    print("RESULTS - Ablation 3: Network Depth")
    print("="*60)
    print(f"{'Model':<20} {'Val IoU':<12} {'Params':<15} {'vs Baseline':<12}")
    print("-"*60)

    baseline_iou = results['Ed7 (4 blocks)']['iou']
    for name, data in results.items():
        diff = data['iou'] - baseline_iou
        diff_str = f"{diff:+.4f}" if 'Ed7' not in name else "-"
        print(f"{name:<20} {data['iou']:.4f}       {data['params']:,}  {diff_str}")

    print("-"*60)
    print(f"\nConclusion:")
    print(f"  Baseline (Ed7, 4 blocks): IoU = {baseline_iou:.4f}")
    print(f"  Shallow (2 blocks): {results['Shallow (2 blocks)']['iou'] - baseline_iou:+.4f}")
    print(f"  Deep (5 blocks): {results['Deep (5 blocks)']['iou'] - baseline_iou:+.4f}")
    print("="*60)

    # 保存結果
    import json
    with open('ablation3_results.json', 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'seed': SEED, 'epochs': EPOCHS,
            'results': {k: {'iou': v['iou'], 'params': v['params']} for k, v in results.items()}
        }, f, indent=2)

    print("\nResults saved to ablation3_results.json")


if __name__ == '__main__':
    main()
