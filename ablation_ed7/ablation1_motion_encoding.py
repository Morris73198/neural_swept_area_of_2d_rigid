"""
Ablation 1: Motion Encoding 的影響
===================================
比較 Proposed (完整模型, with motion) vs No Motion (without motion input)。
兩模型使用相同 U-Net 架構(4 blocks)、相同 Dynamic Scaling 資料、相同 seed。

輸出：
  - ablation1_training_curves.png  (訓練折線圖)
  - ablation1_results.json         (含逐 epoch 數據)
  - 終端輸出表格
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import sys
import json
import time
from datetime import datetime
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Import Proposed model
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
IMAGE_SIZE = 128
TRAIN_RATIO = 0.9

# ==================== Dataset ====================

class SweptAreaDataset(Dataset):
    def __init__(self, data_dir, use_motion=True):
        self.data_dir = data_dir
        self.use_motion = use_motion
        self.samples = sorted([
            f for f in os.listdir(data_dir)
            if f.startswith('sample_') and f.endswith('.npz')
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        data = np.load(os.path.join(self.data_dir, self.samples[idx]))
        input_tensor = torch.stack([
            torch.FloatTensor(data['start_mask']),
            torch.FloatTensor(data['end_mask'])
        ])
        target_tensor = torch.FloatTensor(data['swept_mask']).unsqueeze(0)
        result = {'input': input_tensor, 'target': target_tensor}
        if self.use_motion:
            result['motion'] = torch.FloatTensor(data['delta_pose'])
        return result

# ==================== No-Motion Model ====================

class SimpleUNetNoMotion(nn.Module):
    """4 blocks, same architecture as Proposed but without motion input (2 ch)."""

    def __init__(self):
        super().__init__()
        self.enc1 = self._block(2, 32)
        self.enc2 = self._block(32, 64)
        self.enc3 = self._block(64, 128)
        self.enc4 = self._block(128, 256)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU()
        )
        self.dec4 = self._block(512 + 256, 256)
        self.dec3 = self._block(256 + 128, 128)
        self.dec2 = self._block(128 + 64, 64)
        self.dec1 = self._block(64 + 32, 32)
        self.out_conv = nn.Conv2d(32, 1, 1)
        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

    def _block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU()
        )

    def forward(self, x, motion=None):
        e1 = self.enc1(x);  p1 = self.pool(e1)
        e2 = self.enc2(p1); p2 = self.pool(e2)
        e3 = self.enc3(p2); p3 = self.pool(e3)
        e4 = self.enc4(p3); p4 = self.pool(e4)
        b = self.bottleneck(p4)
        d4 = self.dec4(torch.cat([self.up(b), e4], 1))
        d3 = self.dec3(torch.cat([self.up(d4), e3], 1))
        d2 = self.dec2(torch.cat([self.up(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up(d2), e1], 1))
        return torch.sigmoid(self.out_conv(d1))

# ==================== Helpers ====================

def calc_iou(pred, target, threshold=0.5):
    p = (pred > threshold).float()
    inter = (p * target).sum()
    union = p.sum() + target.sum() - inter
    return ((inter + 1e-6) / (union + 1e-6)).item()


def train_one_model(name, model, train_loader, val_loader, use_motion, device, save_dir):
    params = sum(p.numel() for p in model.parameters())
    print(f"\n{'='*60}")
    print(f"  Training: {name}  |  Params: {params:,}  |  Motion: {'Yes' if use_motion else 'No'}")
    print(f"{'='*60}")

    model = model.to(device)
    criterion = nn.BCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=SCHEDULER_FACTOR, patience=SCHEDULER_PATIENCE
    )

    best_iou = 0.0
    best_epoch = 0
    history = {'train_loss': [], 'train_iou': [], 'val_loss': [], 'val_iou': []}
    model_path = os.path.join(save_dir, f'best_{name.replace(" ", "_").lower()}.pth')

    for epoch in range(EPOCHS):
        # Train
        model.train()
        t_loss, t_iou, n = 0, 0, 0
        for batch in tqdm(train_loader, desc=f"[{name}] Epoch {epoch+1}/{EPOCHS}", leave=False):
            inp = batch['input'].to(device)
            tgt = batch['target'].to(device)
            mot = batch['motion'].to(device) if use_motion else None

            optimizer.zero_grad()
            out = model(inp, mot) if use_motion else model(inp)
            loss = criterion(out, tgt)
            loss.backward()
            optimizer.step()

            t_loss += loss.item(); t_iou += calc_iou(out, tgt); n += 1

        t_loss /= n; t_iou /= n

        # Val
        model.eval()
        v_loss, v_iou, nv = 0, 0, 0
        with torch.no_grad():
            for batch in val_loader:
                inp = batch['input'].to(device)
                tgt = batch['target'].to(device)
                mot = batch['motion'].to(device) if use_motion else None
                out = model(inp, mot) if use_motion else model(inp)
                loss = criterion(out, tgt)
                v_loss += loss.item(); v_iou += calc_iou(out, tgt); nv += 1

        v_loss /= nv; v_iou /= nv

        history['train_loss'].append(t_loss)
        history['train_iou'].append(t_iou)
        history['val_loss'].append(v_loss)
        history['val_iou'].append(v_iou)

        scheduler.step(v_iou)

        marker = ""
        if v_iou > best_iou:
            best_iou = v_iou
            best_epoch = epoch + 1
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_iou': v_iou,
                'params': params,
                'name': name,
            }, model_path)
            marker = " *"

        if (epoch + 1) % 10 == 0 or marker:
            print(f"  Epoch {epoch+1:3d}  Train: loss={t_loss:.4f} iou={t_iou:.4f}  "
                  f"Val: loss={v_loss:.4f} iou={v_iou:.4f}{marker}")

    print(f"\n  Best Val IoU: {best_iou:.6f} @ epoch {best_epoch}")
    return {'name': name, 'best_val_iou': best_iou, 'best_epoch': best_epoch,
            'params': params, 'history': history}


# ==================== Plot ====================

def make_plot(r_full, r_no_motion, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Ablation 1: Motion Encoding', fontsize=15, fontweight='bold')

    epochs = range(1, EPOCHS + 1)

    # Val IoU
    ax = axes[0]
    ax.plot(epochs, r_full['history']['val_iou'], label='Proposed (with Motion)', linewidth=2, color='#2196F3')
    ax.plot(epochs, r_no_motion['history']['val_iou'], label='No Motion', linewidth=2, color='#F44336')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Validation IoU')
    ax.set_title('Validation IoU')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Val Loss
    ax = axes[1]
    ax.plot(epochs, r_full['history']['val_loss'], label='Proposed (with Motion)', linewidth=2, color='#2196F3')
    ax.plot(epochs, r_no_motion['history']['val_loss'], label='No Motion', linewidth=2, color='#F44336')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Validation Loss')
    ax.set_title('Validation Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# ==================== Main ====================

def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    ds_path = os.path.join(script_dir, '..', 'dataset_ed5')

    # Datasets
    ds_motion = SweptAreaDataset(ds_path, use_motion=True)
    ds_no_motion = SweptAreaDataset(ds_path, use_motion=False)

    n_train = int(TRAIN_RATIO * len(ds_motion))
    n_val = len(ds_motion) - n_train
    gen = torch.Generator().manual_seed(SEED)
    train_idx, val_idx = torch.utils.data.random_split(range(len(ds_motion)), [n_train, n_val], generator=gen)
    ti, vi = train_idx.indices, val_idx.indices

    train_loader_m = DataLoader(torch.utils.data.Subset(ds_motion, ti), batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader_m   = DataLoader(torch.utils.data.Subset(ds_motion, vi), batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    train_loader_nm = DataLoader(torch.utils.data.Subset(ds_no_motion, ti), batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader_nm   = DataLoader(torch.utils.data.Subset(ds_no_motion, vi), batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    print(f"Dataset: {len(ds_motion)} samples (train={n_train}, val={n_val})")

    save_dir = os.path.join(script_dir, 'ablation1_model')
    os.makedirs(save_dir, exist_ok=True)

    # --- Train Proposed (Full) ---
    torch.manual_seed(SEED); np.random.seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
    r_full = train_one_model("Proposed (with Motion)", SimpleUNetEd7(in_channels=2),
                             train_loader_m, val_loader_m, use_motion=True, device=device,
                             save_dir=save_dir)

    # --- Train No Motion ---
    torch.manual_seed(SEED); np.random.seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
    r_nm = train_one_model("No Motion", SimpleUNetNoMotion(),
                           train_loader_nm, val_loader_nm, use_motion=False, device=device,
                           save_dir=save_dir)

    # --- Table ---
    print("\n" + "=" * 70)
    print("  Table 4: Motion Encoding Ablation")
    print("=" * 70)
    print(f"  {'Model':<25} {'Motion Input':>13} {'Val IoU':>10} {'Best Epoch':>11}")
    print("-" * 70)
    print(f"  {'Proposed (Full)':<25} {'Yes':>13} {r_full['best_val_iou']:>10.6f} {r_full['best_epoch']:>11}")
    print(f"  {'Ablation (No Motion)':<25} {'No':>13} {r_nm['best_val_iou']:>10.6f} {r_nm['best_epoch']:>11}")
    print("=" * 70)

    diff = r_full['best_val_iou'] - r_nm['best_val_iou']
    print(f"\n  IoU drop without Motion: {diff:.6f} ({diff / r_full['best_val_iou'] * 100:.2f}%)")

    # --- Plot ---
    plot_path = os.path.join(script_dir, 'ablation1_training_curves.png')
    make_plot(r_full, r_nm, plot_path)
    print(f"\n  Plot saved: {plot_path}")

    # --- JSON ---
    json_path = os.path.join(script_dir, 'ablation1_results.json')
    output = {
        'timestamp': datetime.now().isoformat(),
        'config': {'seed': SEED, 'epochs': EPOCHS, 'batch_size': BATCH_SIZE,
                   'lr': LR, 'train_ratio': TRAIN_RATIO},
        'Proposed (Full)': {
            'motion_input': True, 'best_val_iou': r_full['best_val_iou'],
            'best_epoch': r_full['best_epoch'], 'params': r_full['params'],
            'history': r_full['history'],
        },
        'Ablation (No Motion)': {
            'motion_input': False, 'best_val_iou': r_nm['best_val_iou'],
            'best_epoch': r_nm['best_epoch'], 'params': r_nm['params'],
            'history': r_nm['history'],
        },
    }
    with open(json_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"  JSON saved: {json_path}")


if __name__ == '__main__':
    main()
