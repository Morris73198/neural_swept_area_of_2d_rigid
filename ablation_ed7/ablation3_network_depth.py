"""
Ablation 3: Network Depth
==========================
比較三種 U-Net 深度：
  - Shallow  : 2 encoder blocks (64->128)
  - Proposed : 4 encoder blocks (32->64->128->256)
  - Deep     : 5 encoder blocks (32->64->128->256->512)

所有模型使用相同 Dynamic Scaling 資料、Motion Encoding、相同 seed。

輸出：
  - ablation3_model/best_shallow.pth
  - ablation3_model/best_proposed.pth
  - ablation3_model/best_deep.pth
  - ablation3_training_curves.png
  - ablation3_results.json

Usage:
    python ablation3_network_depth.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import sys
import json
from datetime import datetime
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Import Proposed model (4 blocks)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'edition7'))
from train_swept_area_net_ed7 import SimpleUNetEd7

# ==================== Config ====================

SEED = 42
BATCH_SIZE = 32
EPOCHS = 100
LR = 1e-3
WEIGHT_DECAY = 1e-4
SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 5
TRAIN_RATIO = 0.9


# ==================== Models ====================

def _block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(),
        nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(),
    )


class UNetShallow(nn.Module):
    """2 encoder blocks: 64 -> 128"""
    def __init__(self):
        super().__init__()
        self.enc1 = _block(5, 64)
        self.enc2 = _block(64, 128)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU())
        self.dec2 = _block(256 + 128, 128)
        self.dec1 = _block(128 + 64, 64)
        self.out_conv = nn.Conv2d(64, 1, 1)
        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

    def forward(self, x, motion):
        b, _, h, w = x.shape
        x = torch.cat([x, motion.view(b, 3, 1, 1).expand(b, 3, h, w)], 1)
        e1 = self.enc1(x);  p1 = self.pool(e1)
        e2 = self.enc2(p1); p2 = self.pool(e2)
        bt = self.bottleneck(p2)
        d2 = self.dec2(torch.cat([self.up(bt), e2], 1))
        d1 = self.dec1(torch.cat([self.up(d2), e1], 1))
        return torch.sigmoid(self.out_conv(d1))


class UNetDeep(nn.Module):
    """5 encoder blocks: 32 -> 64 -> 128 -> 256 -> 512"""
    def __init__(self):
        super().__init__()
        self.enc1 = _block(5, 32)
        self.enc2 = _block(32, 64)
        self.enc3 = _block(64, 128)
        self.enc4 = _block(128, 256)
        self.enc5 = _block(256, 512)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(512, 1024, 3, padding=1), nn.BatchNorm2d(1024), nn.ReLU(),
            nn.Conv2d(1024, 1024, 3, padding=1), nn.BatchNorm2d(1024), nn.ReLU())
        self.dec5 = _block(1024 + 512, 512)
        self.dec4 = _block(512 + 256, 256)
        self.dec3 = _block(256 + 128, 128)
        self.dec2 = _block(128 + 64, 64)
        self.dec1 = _block(64 + 32, 32)
        self.out_conv = nn.Conv2d(32, 1, 1)
        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

    def forward(self, x, motion):
        b, _, h, w = x.shape
        x = torch.cat([x, motion.view(b, 3, 1, 1).expand(b, 3, h, w)], 1)
        e1 = self.enc1(x);  p1 = self.pool(e1)
        e2 = self.enc2(p1); p2 = self.pool(e2)
        e3 = self.enc3(p2); p3 = self.pool(e3)
        e4 = self.enc4(p3); p4 = self.pool(e4)
        e5 = self.enc5(p4); p5 = self.pool(e5)
        bt = self.bottleneck(p5)
        d5 = self.dec5(torch.cat([self.up(bt), e5], 1))
        d4 = self.dec4(torch.cat([self.up(d5), e4], 1))
        d3 = self.dec3(torch.cat([self.up(d4), e3], 1))
        d2 = self.dec2(torch.cat([self.up(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up(d2), e1], 1))
        return torch.sigmoid(self.out_conv(d1))


# ==================== Dataset ====================

class SweptAreaDataset(Dataset):
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.samples = sorted([f for f in os.listdir(data_dir)
                                if f.startswith('sample_') and f.endswith('.npz')])
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        data = np.load(os.path.join(self.data_dir, self.samples[idx]))
        inp = torch.stack([torch.FloatTensor(data['start_mask']),
                           torch.FloatTensor(data['end_mask'])])
        tgt = torch.FloatTensor(data['swept_mask']).unsqueeze(0)
        mot = torch.FloatTensor(data['delta_pose'])
        return {'input': inp, 'target': tgt, 'motion': mot}


# ==================== Training ====================

def calc_iou(pred, target, threshold=0.5):
    p = (pred > threshold).float()
    inter = (p * target).sum()
    union = p.sum() + target.sum() - inter
    return ((inter + 1e-6) / (union + 1e-6)).item()


def train_one_model(name, model, train_loader, val_loader, device, save_path):
    params = sum(p.numel() for p in model.parameters())
    print(f"\n{'='*60}")
    print(f"  Training: {name}  |  Params: {params:,}")
    print(f"{'='*60}")

    model = model.to(device)
    criterion = nn.BCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=SCHEDULER_FACTOR, patience=SCHEDULER_PATIENCE)

    best_iou = 0.0; best_epoch = 0
    history = {'train_loss': [], 'train_iou': [], 'val_loss': [], 'val_iou': []}

    for epoch in range(EPOCHS):
        model.train()
        tl, ti, n = 0, 0, 0
        for batch in tqdm(train_loader, desc=f"[{name}] Epoch {epoch+1}/{EPOCHS}", leave=False):
            inp = batch['input'].to(device)
            tgt = batch['target'].to(device)
            mot = batch['motion'].to(device)
            optimizer.zero_grad()
            out = model(inp, mot)
            loss = criterion(out, tgt); loss.backward(); optimizer.step()
            tl += loss.item(); ti += calc_iou(out, tgt); n += 1
        tl /= n; ti /= n

        model.eval()
        vl, vi_v, nv = 0, 0, 0
        with torch.no_grad():
            for batch in val_loader:
                inp = batch['input'].to(device)
                tgt = batch['target'].to(device)
                mot = batch['motion'].to(device)
                out = model(inp, mot)
                loss = criterion(out, tgt)
                vl += loss.item(); vi_v += calc_iou(out, tgt); nv += 1
        vl /= nv; vi_v /= nv

        history['train_loss'].append(tl); history['train_iou'].append(ti)
        history['val_loss'].append(vl); history['val_iou'].append(vi_v)
        scheduler.step(vi_v)

        marker = ""
        if vi_v > best_iou:
            best_iou = vi_v; best_epoch = epoch + 1
            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                         'val_iou': vi_v, 'params': params, 'name': name}, save_path)
            marker = " *"

        if (epoch + 1) % 10 == 0 or marker:
            print(f"  Epoch {epoch+1:3d}  Train: loss={tl:.4f} iou={ti:.4f}  "
                  f"Val: loss={vl:.4f} iou={vi_v:.4f}{marker}")

    print(f"\n  Best Val IoU: {best_iou:.6f} @ epoch {best_epoch}")
    return {'name': name, 'best_val_iou': best_iou, 'best_epoch': best_epoch,
            'params': params, 'history': history}


# ==================== Plot ====================

def make_plot(results, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Ablation 3: Network Depth', fontsize=15, fontweight='bold')
    epochs = range(1, EPOCHS + 1)
    colors = ['#F44336', '#2196F3', '#4CAF50']

    for ax_idx, (key, ylabel, title) in enumerate([
        ('val_iou', 'Validation IoU', 'Validation IoU'),
        ('val_loss', 'Validation Loss', 'Validation Loss'),
    ]):
        ax = axes[ax_idx]
        for r, c in zip(results, colors):
            ax.plot(epochs, r['history'][key], label=r['name'], linewidth=2, color=c)
        ax.set_xlabel('Epoch'); ax.set_ylabel(ylabel); ax.set_title(title)
        ax.legend(); ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# ==================== Main ====================

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    save_dir = os.path.join(script_dir, 'ablation3_model')
    os.makedirs(save_dir, exist_ok=True)

    ds_path = os.path.join(script_dir, '..', 'dataset_ed5')
    if not os.path.exists(ds_path):
        print(f"ERROR: dataset not found: {ds_path}")
        sys.exit(1)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    ds = SweptAreaDataset(ds_path)
    n_train = int(TRAIN_RATIO * len(ds))
    n_val = len(ds) - n_train
    gen = torch.Generator().manual_seed(SEED)
    train_idx, val_idx = torch.utils.data.random_split(range(len(ds)), [n_train, n_val], generator=gen)
    ti, vi = train_idx.indices, val_idx.indices

    train_loader = DataLoader(torch.utils.data.Subset(ds, ti), batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader   = DataLoader(torch.utils.data.Subset(ds, vi), batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    print(f"Dataset: {len(ds)} samples (train={n_train}, val={n_val})")

    experiments = [
        ('Shallow (2 blk)',  UNetShallow(),             'best_shallow.pth'),
        ('Proposed (4 blk)', SimpleUNetEd7(in_channels=2), 'best_proposed.pth'),
        ('Deep (5 blk)',     UNetDeep(),                'best_deep.pth'),
    ]

    all_results = []
    for name, model, filename in experiments:
        torch.manual_seed(SEED); np.random.seed(SEED)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
        r = train_one_model(name, model, train_loader, val_loader, device,
                            os.path.join(save_dir, filename))
        all_results.append(r)

    # Plot
    plot_path = os.path.join(script_dir, 'ablation3_training_curves.png')
    make_plot(all_results, plot_path)
    print(f"\nTraining curves saved: {plot_path}")

    # Table 7
    channels_map = {
        'Shallow (2 blk)':  '64->128',
        'Proposed (4 blk)': '32->64->128->256',
        'Deep (5 blk)':     '32->64->128->256->512',
    }
    blocks_map = {
        'Shallow (2 blk)':  2,
        'Proposed (4 blk)': 4,
        'Deep (5 blk)':     5,
    }

    print("\n" + "=" * 75)
    print("  Table 7: Network Depth Ablation")
    print("=" * 75)
    print(f"  {'Architecture':<20} {'Blocks':>6} {'Channels':<22} {'Params':>10} {'Val IoU':>10}")
    print("-" * 75)
    for r in all_results:
        n = r['name']
        print(f"  {n:<20} {blocks_map[n]:>6} {channels_map[n]:<22} {r['params']:>10,} {r['best_val_iou']:>10.6f}")
    print("=" * 75)

    # JSON
    json_path = os.path.join(script_dir, 'ablation3_results_new.json')
    output = {
        'timestamp': datetime.now().isoformat(),
        'config': {'seed': SEED, 'epochs': EPOCHS, 'batch_size': BATCH_SIZE, 'lr': LR},
    }
    for r in all_results:
        output[r['name']] = {
            'best_val_iou': r['best_val_iou'],
            'best_epoch': r['best_epoch'],
            'params': r['params'],
            'history': r['history'],
        }
    with open(json_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"JSON saved: {json_path}")
    print(f"Models saved: {save_dir}/")


if __name__ == '__main__':
    main()
