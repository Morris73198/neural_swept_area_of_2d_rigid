"""
3D Swept Volume  –  Visualisation Script  (vis_rnn.py)
=======================================================
Loads a trained MultiScaleConvGRUNet3D checkpoint and produces:

  Per sample
  ──────────
  PNG  sample_XXXXXX_vis.png
       6-row × 3-col slice grid
         Row 0  start voxel (t=0)
         Row 1  mid   voxel (t=T//2)
         Row 2  end   voxel (t=T-1)
         Row 3  GT swept volume
         Row 4  Pred swept volume + IoU
         Row 5  Error map |pred - GT|
         Cols   XY │ XZ │ YZ mid-plane

  OBJ  sample_XXXXXX_start.obj       start shape
       sample_XXXXXX_end.obj         end shape
       sample_XXXXXX_gt.obj          GT swept (white)
       sample_XXXXXX_pred.obj        Pred swept (white)
       sample_XXXXXX_combined.obj    GT + Pred coloured by TP/FP/FN
       sample_XXXXXX_combined.mtl
         TP  green  (pred=1 & gt=1)
         FP  red    (pred=1 & gt=0)
         FN  blue   (pred=0 & gt=1)

Usage
─────
  python vis_rnn.py                      # 8 random samples
  python vis_rnn.py --n 20               # 20 random samples
  python vis_rnn.py --idx 0 42 100       # specific samples
  python vis_rnn.py --ckpt runs_rnn/rnn_best.pth --data dataset_rnn --out vis_out_rnn
"""

import argparse
import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch

# ── import model ─────────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from train_rnn import MultiScaleConvGRUNet3D, SweptVolumeRNNDataset


# =============================================================================
#  OBJ / MTL utilities  (self-contained cube-mesh approach)
# =============================================================================

def _cube_faces(x, y, z, base):
    """
    Return 8 vertex coords and 12 triangle faces for a unit cube at (x,y,z).
    base : 1-based index offset (OBJ uses 1-indexed vertices).
    """
    # 8 corners
    verts = [
        (x,   y,   z  ),   # 0
        (x+1, y,   z  ),   # 1
        (x,   y+1, z  ),   # 2
        (x+1, y+1, z  ),   # 3
        (x,   y,   z+1),   # 4
        (x+1, y,   z+1),   # 5
        (x,   y+1, z+1),   # 6
        (x+1, y+1, z+1),   # 7
    ]
    b = base  # 1-based
    tris = [
        # bottom (z=0)
        (b+0, b+1, b+3), (b+0, b+3, b+2),
        # top    (z=1)
        (b+4, b+6, b+7), (b+4, b+7, b+5),
        # front  (y=0)
        (b+0, b+4, b+5), (b+0, b+5, b+1),
        # back   (y=1)
        (b+2, b+3, b+7), (b+2, b+7, b+6),
        # left   (x=0)
        (b+0, b+2, b+6), (b+0, b+6, b+4),
        # right  (x=1)
        (b+1, b+5, b+7), (b+1, b+7, b+3),
    ]
    return verts, tris


def write_single_obj(voxels_bin: np.ndarray, path: str):
    """Write a simple white cube-mesh OBJ for a binary voxel grid."""
    xs, ys, zs = np.where(voxels_bin > 0)
    if len(xs) == 0:
        open(path, 'w').close()
        return
    lines = ["# cube mesh\n"]
    all_verts = []
    all_tris  = []
    for x, y, z in zip(xs, ys, zs):
        base = len(all_verts)
        verts, tris = _cube_faces(int(x), int(y), int(z), base + 1)
        all_verts.extend(verts)
        all_tris.extend(tris)
    for v in all_verts:
        lines.append(f"v {v[0]} {v[1]} {v[2]}\n")
    for t in all_tris:
        lines.append(f"f {t[0]} {t[1]} {t[2]}\n")
    with open(path, 'w') as fh:
        fh.writelines(lines)


def write_combined_obj(pred_bin: np.ndarray,
                       gt_bin:   np.ndarray,
                       obj_path: str):
    """
    Write a coloured combined OBJ + MTL with materials:
      mat_TP  green   (pred=1 & gt=1)
      mat_FP  red     (pred=1 & gt=0)
      mat_FN  blue    (pred=0 & gt=1)
    TN voxels (pred=0 & gt=0) are not emitted.
    """
    p  = pred_bin > 0
    g  = gt_bin   > 0
    TP = (p  &  g)
    FP = (p  & ~g)
    FN = (~p &  g)

    mtl_path = obj_path.replace('.obj', '.mtl')
    mtl_name = os.path.basename(mtl_path)

    # ── MTL file ──────────────────────────────────────────────────────────────
    with open(mtl_path, 'w') as f:
        f.write("# TP / FP / FN materials\n\n")
        f.write("newmtl mat_TP\n"
                "Ka 0.0 0.5 0.0\n"
                "Kd 0.1 0.85 0.1\n"
                "Ks 0.2 0.2 0.2\n"
                "illum 2\n\n")
        f.write("newmtl mat_FP\n"
                "Ka 0.5 0.0 0.0\n"
                "Kd 0.9 0.1 0.1\n"
                "Ks 0.2 0.2 0.2\n"
                "illum 2\n\n")
        f.write("newmtl mat_FN\n"
                "Ka 0.0 0.0 0.5\n"
                "Kd 0.1 0.1 0.9\n"
                "Ks 0.2 0.2 0.2\n"
                "illum 2\n\n")

    # ── OBJ file ──────────────────────────────────────────────────────────────
    # Collect voxels per category
    cats = [
        ('mat_TP', np.argwhere(TP)),
        ('mat_FP', np.argwhere(FP)),
        ('mat_FN', np.argwhere(FN)),
    ]

    lines = [f"mtllib {mtl_name}\n", "# TP/FP/FN coloured swept-volume comparison\n"]
    global_base = 1   # 1-indexed
    all_verts   = []

    face_sections = []   # list of (mat_name, list_of_tri_strings)

    for mat_name, coords in cats:
        if len(coords) == 0:
            continue
        tris_str = []
        for xyz in coords:
            x, y, z = int(xyz[0]), int(xyz[1]), int(xyz[2])
            verts, tris = _cube_faces(x, y, z, global_base)
            all_verts.extend(verts)
            for t in tris:
                tris_str.append(f"f {t[0]} {t[1]} {t[2]}\n")
            global_base += 8
        face_sections.append((mat_name, tris_str))

    for v in all_verts:
        lines.append(f"v {v[0]} {v[1]} {v[2]}\n")

    for mat_name, tris_str in face_sections:
        lines.append(f"\nusemtl {mat_name}\n")
        lines.extend(tris_str)

    with open(obj_path, 'w') as fh:
        fh.writelines(lines)


def export_all_objs(out_dir: str, prefix: str,
                    step_voxels: np.ndarray,
                    swept_gt:    np.ndarray,
                    pred_full:   np.ndarray,
                    thresh: float = 0.5):
    """Export start / end / gt / pred / combined OBJ files."""
    pred_bin = (pred_full  > thresh).astype(np.uint8)
    gt_bin   = (swept_gt   > thresh).astype(np.uint8)
    start_b  = (step_voxels[0]  > thresh).astype(np.uint8)
    end_b    = (step_voxels[-1] > thresh).astype(np.uint8)

    write_single_obj(start_b,  f'{out_dir}/{prefix}_start.obj')
    write_single_obj(end_b,    f'{out_dir}/{prefix}_end.obj')
    write_single_obj(gt_bin,   f'{out_dir}/{prefix}_gt.obj')
    write_single_obj(pred_bin, f'{out_dir}/{prefix}_pred.obj')
    write_combined_obj(pred_bin, gt_bin, f'{out_dir}/{prefix}_combined.obj')


# =============================================================================
#  Inference
# =============================================================================

@torch.no_grad()
def predict(model, step_voxels: np.ndarray, device) -> np.ndarray:
    t             = torch.from_numpy(step_voxels).unsqueeze(0).to(device)
    logits        = model(t)                                    # [1,1,V,V,V]
    pred_residual = torch.sigmoid(logits)[0, 0].cpu().numpy()
    union_v       = np.maximum(step_voxels[0], step_voxels[-1])
    return np.clip(pred_residual + union_v, 0.0, 1.0)


# =============================================================================
#  Per-sample PNG
# =============================================================================

def plot_sample(sample_idx, step_voxels, swept_gt, pred_full, iou, save_path):
    V   = step_voxels.shape[1]
    mid = V // 2
    T   = step_voxels.shape[0]

    # Build TP/FP/FN overlay image (for error row)
    p   = (pred_full > 0.5).astype(float)
    g   = (swept_gt  > 0.5).astype(float)
    # colour channel: R=FP, G=TP, B=FN
    tp = p * g
    fp = p * (1 - g)
    fn = (1 - p) * g
    conf_rgb = np.stack([fp, tp, fn], axis=-1)  # [V,V,V,3]

    rows = [
        (step_voxels[0],      'Start (t=0)',               'Blues',    False, None),
        (step_voxels[T//2],   f'Mid  (t={T//2})',          'Purples',  False, None),
        (step_voxels[-1],     'End  (t=T-1)',               'Greens',   False, None),
        (swept_gt,            'GT swept',                   'Oranges',  False, None),
        (pred_full,           f'Pred swept  IoU={iou:.4f}', 'Reds',     False, None),
        (None,                'TP/FP/FN  (G/R/B)',          None,       True,  conf_rgb),
    ]

    slice_fns = [
        ('XY  z=mid', lambda v: v[mid, :, :]),
        ('XZ  y=mid', lambda v: v[:, mid, :]),
        ('YZ  x=mid', lambda v: v[:, :, mid]),
    ]

    fig = plt.figure(figsize=(13, 24))
    gs  = gridspec.GridSpec(6, 3, hspace=0.08, wspace=0.04,
                            top=0.95, bottom=0.025, left=0.10, right=0.97)

    for r, (vol, title, cmap, is_rgb, rgb_vol) in enumerate(rows):
        for c, (plane_label, slicefn) in enumerate(slice_fns):
            ax = fig.add_subplot(gs[r, c])
            if is_rgb:
                sl = slicefn(rgb_vol)          # [V,V,3]
                ax.imshow(sl, origin='lower', interpolation='nearest')
                if c == 2 and r == 5:          # legend on last column
                    legend_els = [
                        Patch(facecolor=(0.1, 0.85, 0.1), label='TP'),
                        Patch(facecolor=(0.9, 0.1, 0.1),  label='FP'),
                        Patch(facecolor=(0.1, 0.1, 0.9),  label='FN'),
                    ]
                    ax.legend(handles=legend_els, fontsize=6,
                              loc='lower right', framealpha=0.6)
            else:
                sl = slicefn(vol)
                ax.imshow(sl, cmap=cmap, origin='lower',
                          interpolation='nearest', vmin=0, vmax=1)
            ax.axis('off')
            if c == 0:
                ax.set_ylabel(title, fontsize=7, labelpad=3)
                ax.yaxis.set_visible(True)
                ax.set_yticks([])
            if r == 0:
                ax.set_title(plane_label, fontsize=8)

    fig.suptitle(
        f"Sample {sample_idx}  │  V={V}³  T={T}  │  IoU = {iou:.4f}",
        fontsize=10, y=0.975
    )
    plt.savefig(save_path, dpi=90, bbox_inches='tight')
    plt.close()
    print(f"  [sample {sample_idx:>5}]  IoU={iou:.4f}  → {save_path}")


# =============================================================================
#  Metrics
# =============================================================================

def compute_iou(pred, gt, thresh=0.5):
    p = pred > thresh
    g = gt   > thresh
    return float((p & g).sum() + 1e-6) / float((p | g).sum() + 1e-6)


def print_confusion(pred_bin, gt_bin):
    p, g = pred_bin > 0, gt_bin > 0
    TP = int((p  &  g).sum())
    FP = int((p  & ~g).sum())
    FN = int((~p &  g).sum())
    TN = int((~p & ~g).sum())
    total = TP + FP + FN + TN
    print(f"    TP={TP:>7}  FP={FP:>7}  FN={FN:>7}  TN={TN:>7}  "
          f"(total={total})")


# =============================================================================
#  Main
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(description='Visualise MultiScaleConvGRUNet3D')
    p.add_argument('--ckpt',    default='runs_rnn/rnn_best.pth')
    p.add_argument('--data',    default='dataset_rnn')
    p.add_argument('--out',     default='vis_out_rnn')
    p.add_argument('--n',       type=int, default=8,  help='Number of samples')
    p.add_argument('--idx',     type=int, nargs='*',  help='Specific sample indices')
    p.add_argument('--base_ch', type=int, default=32)
    p.add_argument('--thresh',  type=float, default=0.5)
    p.add_argument('--seed',    type=int, default=0)
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.out, exist_ok=True)

    # ── Load model ────────────────────────────────────────────────────────────
    if not os.path.isfile(args.ckpt):
        print(f"[ERROR] Checkpoint not found: {args.ckpt}")
        sys.exit(1)
    model = MultiScaleConvGRUNet3D(base_ch=args.base_ch, tbptt_steps=1).to(device)
    ck    = torch.load(args.ckpt, map_location='cpu')
    state = ck.get('model', ck)
    if ck.get('ema') and ck['ema'].get('shadow'):
        shadow      = ck['ema']['shadow']
        model_state = model.state_dict()
        ema_state   = {k: shadow[k].to(model_state[k].dtype)
                       for k in model_state if k in shadow}
        missing = [k for k in model_state if k not in shadow]
        if missing:
            model.load_state_dict(state)
            print(f"  Loaded raw weights  (EMA missing {len(missing)} keys)")
        else:
            model.load_state_dict(ema_state)
            print(f"  Loaded EMA weights  from {args.ckpt}")
    else:
        model.load_state_dict(state)
        print(f"  Loaded weights  from {args.ckpt}")
    model.eval()
    print(f"  Best val IoU (checkpoint): {ck.get('best_iou', '?')}")

    # ── Dataset ───────────────────────────────────────────────────────────────
    ds = SweptVolumeRNNDataset(args.data, augment=False)
    print(f"  Dataset : {len(ds)} samples  ({args.data}/)")

    np.random.seed(args.seed)
    indices = args.idx if args.idx else \
              np.random.choice(len(ds), size=min(args.n, len(ds)),
                               replace=False).tolist()
    print(f"  Samples : {len(indices)}  →  {args.out}/\n")

    ious = []
    for idx in indices:
        raw         = np.load(os.path.join(args.data, ds.files[idx]))
        step_voxels = raw['step_voxels'].astype(np.float32)
        swept_gt    = raw['swept_voxel'].astype(np.float32)

        pred_full = predict(model, step_voxels, device)
        iou       = compute_iou(pred_full, swept_gt, args.thresh)
        ious.append(iou)

        pfx = f'sample_{idx:06d}'

        # PNG slice grid
        plot_sample(idx, step_voxels, swept_gt, pred_full, iou,
                    save_path=os.path.join(args.out, f'{pfx}_vis.png'))

        # OBJ (always)
        export_all_objs(args.out, pfx, step_voxels, swept_gt, pred_full,
                        thresh=args.thresh)
        print_confusion(pred_full > args.thresh, swept_gt > args.thresh)

    # ── Summary ───────────────────────────────────────────────────────────────
    ious = np.array(ious)
    print(f"\n  {'─'*44}")
    print(f"  Mean IoU   {ious.mean():.4f}")
    print(f"  Std  IoU   {ious.std():.4f}")
    print(f"  Min  IoU   {ious.min():.4f}  (sample {indices[int(ious.argmin())]})")
    print(f"  Max  IoU   {ious.max():.4f}  (sample {indices[int(ious.argmax())]})")
    print(f"  {'─'*44}")
    print(f"\n  PNG  →  {args.out}/*_vis.png")
    print(f"  OBJ  →  {args.out}/*_start.obj  *_end.obj  *_gt.obj  *_pred.obj")
    print(f"  OBJ  →  {args.out}/*_combined.obj  +  *_combined.mtl")
    print(f"           (TP=green  FP=red  FN=blue  TN=hidden)")

    # ── IoU histogram ─────────────────────────────────────────────────────────
    if len(ious) >= 4:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(ious, bins=20, range=(0, 1), color='steelblue', edgecolor='white')
        ax.axvline(ious.mean(),    color='red',    ls='--',
                   label=f'Mean   {ious.mean():.4f}')
        ax.axvline(np.median(ious), color='orange', ls=':',
                   label=f'Median {np.median(ious):.4f}')
        ax.set_xlabel('IoU'); ax.set_ylabel('Count')
        ax.set_title('MultiScaleConvGRUNet3D – IoU Distribution')
        ax.legend()
        hist_path = os.path.join(args.out, 'iou_histogram.png')
        plt.savefig(hist_path, dpi=100, bbox_inches='tight')
        plt.close()
        print(f"  Histogram → {hist_path}")


if __name__ == '__main__':
    main()
