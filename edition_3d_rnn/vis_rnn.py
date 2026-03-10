"""
3D Swept Volume  –  Visualisation Script  (vis_rnn.py)
=======================================================
Loads a trained MultiScaleConvGRUNet3D checkpoint and visualises
predictions on samples from dataset_rnn/.

Output per sample
─────────────────
  1. Slice grid (PNG)
       Row 0 : start voxel  (t=0)
       Row 1 : mid  voxel   (t=T//2)
       Row 2 : end  voxel   (t=-1)
       Row 3 : GT  swept volume
       Row 4 : Pred swept volume  (max(sigmoid(pred_residual), union))
       Row 5 : Error map  (|pred − GT|)
       Columns: XY slice │ XZ slice │ YZ slice

  2. OBJ files  (if scikit-image available)
       pred_swept.obj   ← predicted swept volume mesh
       gt_swept.obj     ← ground truth mesh
       start.obj        ← start shape
       end.obj          ← end shape

Usage
─────
  # visualise 8 random samples
  python vis_rnn.py

  # specify checkpoint + dataset + output dir + number of samples
  python vis_rnn.py --ckpt runs_rnn/rnn_best.pth \\
                    --data dataset_rnn \\
                    --out  vis_out_rnn \\
                    --n    8

  # export OBJ meshes as well
  python vis_rnn.py --obj

  # pick specific sample indices
  python vis_rnn.py --idx 0 42 100 999
"""

import argparse
import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize

# ── import model from same folder ────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from train_rnn import MultiScaleConvGRUNet3D, SweptVolumeRNNDataset

# ── OBJ export (optional, reuse from ghd_3d) ─────────────────────────────────
_ED3D = os.path.join(_HERE, '..', 'edition_3d')
sys.path.insert(0, _ED3D)
try:
    from ghd_3d import _write_marching_cubes_obj, _write_cube_mesh_obj, HAS_SKIMAGE
except ImportError:
    HAS_SKIMAGE = False
    def _write_cube_mesh_obj(v, p): pass
    def _write_marching_cubes_obj(v, p): pass


# =============================================================================
#  Inference helper
# =============================================================================

@torch.no_grad()
def predict(model, step_voxels: np.ndarray, device) -> np.ndarray:
    """
    Run model on one sample.

    Args:
      step_voxels : [T, V, V, V] float32 in [0, 1]
    Returns:
      pred_full   : [V, V, V]  float32 in [0, 1]  (full swept, after adding union)
    """
    t = torch.from_numpy(step_voxels).unsqueeze(0).to(device)  # [1, T, V, V, V]
    logits = model(t)                                           # [1, 1, V, V, V]
    pred_residual = torch.sigmoid(logits)[0, 0].cpu().numpy()  # [V, V, V]

    start_v = step_voxels[0]
    end_v   = step_voxels[-1]
    union_v = np.maximum(start_v, end_v)
    pred_full = np.clip(pred_residual + union_v, 0.0, 1.0)
    return pred_full


# =============================================================================
#  Per-sample plot
# =============================================================================

def plot_sample(sample_idx: int,
                step_voxels: np.ndarray,
                swept_gt:    np.ndarray,
                pred_full:   np.ndarray,
                iou:         float,
                save_path:   str):
    """
    6-row × 3-col slice grid.
    Rows: start | mid | end | GT swept | pred swept | error
    Cols: XY (axial) | XZ (coronal) | YZ (sagittal)
    """
    V   = step_voxels.shape[1]
    mid = V // 2
    T   = step_voxels.shape[0]

    rows = [
        (step_voxels[0],          'Start voxel  (t=0)',            'Blues',   False),
        (step_voxels[T // 2],     f'Mid voxel   (t={T//2}/{T-1})', 'Purples', False),
        (step_voxels[-1],         'End voxel    (t=T)',             'Greens',  False),
        (swept_gt,                'GT swept volume',                'Oranges', False),
        (pred_full,               f'Pred swept  IoU={iou:.4f}',    'Reds',    False),
        (np.abs(pred_full - swept_gt), 'Error  |pred − GT|',       'hot',     True),
    ]

    fig = plt.figure(figsize=(13, 22))
    gs  = gridspec.GridSpec(6, 3, hspace=0.08, wspace=0.04,
                            top=0.95, bottom=0.02, left=0.04, right=0.96)

    slice_fns = [
        ('XY  z=mid', lambda v: v[mid, :, :]),
        ('XZ  y=mid', lambda v: v[:, mid, :]),
        ('YZ  x=mid', lambda v: v[:, :, mid]),
    ]

    for r, (vol, title, cmap, do_norm) in enumerate(rows):
        for c, (plane_label, slicefn) in enumerate(slice_fns):
            ax  = fig.add_subplot(gs[r, c])
            sl  = slicefn(vol)
            kw  = dict(cmap=cmap, origin='lower', interpolation='nearest',
                       vmin=0, vmax=1) if not do_norm else \
                  dict(cmap=cmap, origin='lower', interpolation='nearest')
            im  = ax.imshow(sl, **kw)
            ax.axis('off')
            if c == 0:
                ax.set_ylabel(title, fontsize=7, labelpad=2)
                ax.yaxis.set_visible(True)
                ax.set_yticks([])
            if r == 0:
                ax.set_title(plane_label, fontsize=8)

    fig.suptitle(
        f"Sample {sample_idx}  |  V={V}³  T={T} keyframes  |  "
        f"Pred IoU = {iou:.4f}",
        fontsize=10, y=0.975
    )
    plt.savefig(save_path, dpi=90, bbox_inches='tight')
    plt.close()
    print(f"  [sample {sample_idx:>5}]  IoU={iou:.4f}  → {save_path}")


# =============================================================================
#  IoU helper
# =============================================================================

def compute_iou(pred: np.ndarray, gt: np.ndarray, thresh: float = 0.5) -> float:
    p = pred > thresh
    g = gt   > thresh
    inter = (p & g).sum()
    union = (p | g).sum()
    return float(inter + 1e-6) / float(union + 1e-6)


# =============================================================================
#  OBJ export
# =============================================================================

def export_objs(out_dir: str, prefix: str,
                step_voxels: np.ndarray,
                swept_gt:    np.ndarray,
                pred_full:   np.ndarray):
    fn = _write_marching_cubes_obj if HAS_SKIMAGE else _write_cube_mesh_obj
    fn((step_voxels[0]    > 0.5).astype(np.uint8), f'{out_dir}/{prefix}_start.obj')
    fn((step_voxels[-1]   > 0.5).astype(np.uint8), f'{out_dir}/{prefix}_end.obj')
    fn((swept_gt          > 0.5).astype(np.uint8), f'{out_dir}/{prefix}_gt.obj')
    fn((pred_full         > 0.5).astype(np.uint8), f'{out_dir}/{prefix}_pred.obj')


# =============================================================================
#  Main
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(description='Visualise MultiScaleConvGRUNet3D predictions')
    p.add_argument('--ckpt',     default='runs_rnn/rnn_best.pth', help='Model checkpoint')
    p.add_argument('--data',     default='dataset_rnn',           help='dataset_rnn/ path')
    p.add_argument('--out',      default='vis_out_rnn',           help='Output folder')
    p.add_argument('--n',        type=int, default=8,             help='Number of samples')
    p.add_argument('--idx',      type=int, nargs='*',             help='Specific sample indices')
    p.add_argument('--obj',      action='store_true',             help='Also export OBJ meshes')
    p.add_argument('--base_ch',  type=int, default=32)
    p.add_argument('--thresh',   type=float, default=0.5,         help='Binarisation threshold')
    p.add_argument('--seed',     type=int, default=0)
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.out, exist_ok=True)

    # ── Load model ────────────────────────────────────────────────────────────
    model = MultiScaleConvGRUNet3D(base_ch=args.base_ch, tbptt_steps=1).to(device)
    if not os.path.isfile(args.ckpt):
        print(f"[ERROR] Checkpoint not found: {args.ckpt}")
        print("  Run train_rnn.py first, or specify --ckpt <path>")
        sys.exit(1)

    ck = torch.load(args.ckpt, map_location='cpu')
    # Support both raw state-dict and full checkpoint dict
    state = ck.get('model', ck)
    # Also try EMA shadow weights if available (usually better)
    if ck.get('ema') and ck['ema'].get('shadow'):
        shadow = ck['ema']['shadow']
        # Convert EMA shadow (float32) to match model dtype
        model_state = model.state_dict()
        ema_state   = {k: shadow[k].to(model_state[k].dtype)
                       for k in model_state if k in shadow}
        missing = [k for k in model_state if k not in shadow]
        if missing:
            print(f"  [warn] EMA missing {len(missing)} keys, using raw model weights")
            model.load_state_dict(state)
        else:
            model.load_state_dict(ema_state)
            print(f"  Loaded EMA weights from {args.ckpt}")
    else:
        model.load_state_dict(state)
        print(f"  Loaded model weights from {args.ckpt}")

    model.eval()

    best_iou = ck.get('best_iou', '?')
    print(f"  Best val IoU (from checkpoint): {best_iou}")

    # ── Load dataset ──────────────────────────────────────────────────────────
    ds = SweptVolumeRNNDataset(args.data, augment=False)
    print(f"  Dataset: {len(ds)} samples in {args.data}/")

    # Select sample indices
    np.random.seed(args.seed)
    if args.idx:
        indices = args.idx
    else:
        indices = np.random.choice(len(ds), size=min(args.n, len(ds)), replace=False).tolist()

    print(f"  Visualising {len(indices)} samples → {args.out}/\n")
    print(f"  {'Sample':>8}  {'IoU':>7}")
    print(f"  {'─'*8}  {'─'*7}")

    ious = []
    for idx in indices:
        raw  = np.load(os.path.join(args.data, ds.files[idx]))
        step_voxels = raw['step_voxels'].astype(np.float32)   # [T, V, V, V]
        swept_gt    = raw['swept_voxel'].astype(np.float32)   # [V, V, V]

        pred_full = predict(model, step_voxels, device)
        iou       = compute_iou(pred_full, swept_gt, args.thresh)
        ious.append(iou)

        # Slice plot
        plot_sample(
            idx, step_voxels, swept_gt, pred_full, iou,
            save_path=os.path.join(args.out, f'sample_{idx:06d}_vis.png')
        )

        # OBJ export (optional)
        if args.obj:
            export_objs(args.out, f'sample_{idx:06d}',
                        step_voxels, swept_gt, pred_full)

    # ── Summary ───────────────────────────────────────────────────────────────
    ious = np.array(ious)
    print(f"\n  {'─'*40}")
    print(f"  Mean IoU : {ious.mean():.4f}")
    print(f"  Std  IoU : {ious.std():.4f}")
    print(f"  Min  IoU : {ious.min():.4f}  (sample {indices[ious.argmin()]})")
    print(f"  Max  IoU : {ious.max():.4f}  (sample {indices[ious.argmax()]})")
    print(f"  {'─'*40}")
    print(f"\n  PNG files saved to  {args.out}/")
    if args.obj:
        method = 'marching cubes' if HAS_SKIMAGE else 'cube mesh (install scikit-image for smooth meshes)'
        print(f"  OBJ files saved to  {args.out}/  (method: {method})")

    # ── IoU histogram ─────────────────────────────────────────────────────────
    if len(ious) >= 4:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(ious, bins=20, range=(0, 1), color='steelblue', edgecolor='white')
        ax.axvline(ious.mean(), color='red',    linestyle='--', label=f'Mean {ious.mean():.4f}')
        ax.axvline(np.median(ious), color='orange', linestyle=':', label=f'Median {np.median(ious):.4f}')
        ax.set_xlabel('IoU'); ax.set_ylabel('Count')
        ax.set_title('MultiScaleConvGRUNet3D – IoU Distribution')
        ax.legend()
        hist_path = os.path.join(args.out, 'iou_histogram.png')
        plt.savefig(hist_path, dpi=100, bbox_inches='tight')
        plt.close()
        print(f"  IoU histogram  → {hist_path}")


if __name__ == '__main__':
    main()
