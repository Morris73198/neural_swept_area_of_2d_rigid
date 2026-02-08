"""
Ablation 2 - Training: Dynamic Scaling vs No Scaling
=====================================================
使用 ablation2_GD_no_scale.py 產生的配對資料集訓練兩個模型。

前置：先執行 python ablation2_GD_no_scale.py

輸出：
  - ablation2_model/best_proposed_(with_scaling).pth
  - ablation2_model/best_no_scaling.pth
  - ablation2_training_curves.png
  - ablation2_train_results.json

Usage:
    python ablation2_train.py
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
TRAIN_RATIO = 0.9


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

def make_plot(r_proposed, r_noscale, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Ablation 2: Dynamic Scaling', fontsize=15, fontweight='bold')
    epochs = range(1, EPOCHS + 1)

    ax = axes[0]
    ax.plot(epochs, r_proposed['history']['val_iou'], label='Proposed (with Scaling)', linewidth=2, color='#2196F3')
    ax.plot(epochs, r_noscale['history']['val_iou'], label='No Scaling', linewidth=2, color='#F44336')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Validation IoU'); ax.set_title('Validation IoU')
    ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(epochs, r_proposed['history']['val_loss'], label='Proposed (with Scaling)', linewidth=2, color='#2196F3')
    ax.plot(epochs, r_noscale['history']['val_loss'], label='No Scaling', linewidth=2, color='#F44336')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Validation Loss'); ax.set_title('Validation Loss')
    ax.legend(); ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# ==================== Main ====================

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    save_dir = os.path.join(script_dir, 'ablation2_model')
    os.makedirs(save_dir, exist_ok=True)

    dir_dyn = os.path.join(script_dir, 'dataset_ablation2_dynamic')
    dir_fix = os.path.join(script_dir, 'dataset_ablation2_no_scaling')

    for d, label in [(dir_dyn, 'Dynamic'), (dir_fix, 'No-scaling')]:
        if not os.path.exists(d):
            print(f"ERROR: {label} dataset not found: {d}")
            print("Please run: python ablation2_GD_no_scale.py")
            sys.exit(1)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load datasets
    ds_dyn = SweptAreaDataset(dir_dyn)
    ds_fix = SweptAreaDataset(dir_fix)
    print(f"Dynamic scaling dataset: {len(ds_dyn)} samples")
    print(f"No scaling dataset:      {len(ds_fix)} samples")

    n_train = int(TRAIN_RATIO * len(ds_dyn))
    n_val = len(ds_dyn) - n_train

    # Same split indices for both
    gen1 = torch.Generator().manual_seed(SEED)
    idx1 = torch.utils.data.random_split(range(len(ds_dyn)), [n_train, n_val], generator=gen1)
    ti1, vi1 = idx1[0].indices, idx1[1].indices

    gen2 = torch.Generator().manual_seed(SEED)
    idx2 = torch.utils.data.random_split(range(len(ds_fix)), [n_train, n_val], generator=gen2)
    ti2, vi2 = idx2[0].indices, idx2[1].indices

    loader_dyn_tr = DataLoader(torch.utils.data.Subset(ds_dyn, ti1), batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    loader_dyn_va = DataLoader(torch.utils.data.Subset(ds_dyn, vi1), batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    loader_fix_tr = DataLoader(torch.utils.data.Subset(ds_fix, ti2), batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    loader_fix_va = DataLoader(torch.utils.data.Subset(ds_fix, vi2), batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    # Train Proposed (with dynamic scaling)
    torch.manual_seed(SEED); np.random.seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
    path_proposed = os.path.join(save_dir, 'best_proposed_(with_scaling).pth')
    r_proposed = train_one_model("Proposed (with Scaling)", SimpleUNetEd7(in_channels=2),
                                  loader_dyn_tr, loader_dyn_va, device, path_proposed)

    # Train No Scaling
    torch.manual_seed(SEED); np.random.seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
    path_noscale = os.path.join(save_dir, 'best_no_scaling.pth')
    r_noscale = train_one_model("No Scaling", SimpleUNetEd7(in_channels=2),
                                 loader_fix_tr, loader_fix_va, device, path_noscale)

    # Plot
    plot_path = os.path.join(script_dir, 'ablation2_training_curves.png')
    make_plot(r_proposed, r_noscale, plot_path)
    print(f"\nTraining curves saved: {plot_path}")

    # Table
    print("\n" + "=" * 60)
    print(f"  {'Model':<28} {'Val IoU':>10} {'Best Epoch':>11}")
    print("-" * 60)
    print(f"  {'Proposed (with Scaling)':<28} {r_proposed['best_val_iou']:>10.6f} {r_proposed['best_epoch']:>11}")
    print(f"  {'No Scaling':<28} {r_noscale['best_val_iou']:>10.6f} {r_noscale['best_epoch']:>11}")
    print("=" * 60)

    # Save JSON
    json_path = os.path.join(script_dir, 'ablation2_train_results.json')
    output = {
        'timestamp': datetime.now().isoformat(),
        'config': {'seed': SEED, 'epochs': EPOCHS, 'batch_size': BATCH_SIZE, 'lr': LR},
        'Proposed (with Scaling)': {
            'best_val_iou': r_proposed['best_val_iou'],
            'best_epoch': r_proposed['best_epoch'],
            'params': r_proposed['params'],
            'history': r_proposed['history'],
        },
        'No Scaling': {
            'best_val_iou': r_noscale['best_val_iou'],
            'best_epoch': r_noscale['best_epoch'],
            'params': r_noscale['params'],
            'history': r_noscale['history'],
        },
    }
    with open(json_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"JSON saved: {json_path}")


if __name__ == '__main__':
    main()
