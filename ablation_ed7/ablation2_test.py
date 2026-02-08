"""
Ablation 2 - Non-interactive Test
===================================
給定形狀、起始姿態、終點姿態，輸出 Proposed vs NoScale 的比較圖。
邏輯與 ablation2_d.py 完全一致。

前置：
    python ablation2_train.py

Usage:
    python t2.py
    python t2.py --out result.png
"""

import numpy as np
import math
import os
import sys
import argparse
import cv2
from dataclasses import dataclass

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'edition7'))
from train_swept_area_net_ed7 import SimpleUNetEd7

# ==================== Constants ====================

FIXED_WS_MIN = -500.0
FIXED_WS_MAX = 1500.0
FIXED_WS_RANGE = FIXED_WS_MAX - FIXED_WS_MIN
IMAGE_SIZE = 128
TARGET_OBJECT_RATIO = 0.6


# ==================== Core ====================

@dataclass
class Config:
    x: float
    y: float
    theta: float


class Polygon:
    def __init__(self, vertices):
        self.x = 0.0; self.y = 0.0; self.theta = 0.0
        self.vertices = vertices

    def set_config(self, cfg):
        self.x = cfg.x; self.y = cfg.y; self.theta = cfg.theta

    def get_global_vertices(self):
        c, s = math.cos(self.theta), math.sin(self.theta)
        return [(self.x + vx*c - vy*s, self.y + vx*s + vy*c)
                for vx, vy in self.vertices]


# ==================== Mask Helpers (same as d.py) ====================

def polygon_to_mask_dynamic(vertices, cx, cy, sf):
    mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    pv = []
    for x, y in vertices:
        px = np.clip(int(IMAGE_SIZE / 2 + (x - cx) * sf), 0, IMAGE_SIZE - 1)
        py = np.clip(int(IMAGE_SIZE / 2 - (y - cy) * sf), 0, IMAGE_SIZE - 1)
        pv.append((px, py))
    if len(pv) >= 3:
        cv2.fillPoly(mask, [np.array(pv, dtype=np.int32)], 1)
    return mask


def polygon_to_mask_fixed(vertices):
    mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    pv = []
    for x, y in vertices:
        px = np.clip(int((x - FIXED_WS_MIN) / FIXED_WS_RANGE * (IMAGE_SIZE - 1)), 0, IMAGE_SIZE - 1)
        py = np.clip(int((IMAGE_SIZE - 1) - (y - FIXED_WS_MIN) / FIXED_WS_RANGE * (IMAGE_SIZE - 1)), 0, IMAGE_SIZE - 1)
        pv.append((px, py))
    if len(pv) >= 3:
        cv2.fillPoly(mask, [np.array(pv, dtype=np.int32)], 1)
    return mask


# ==================== GT Generation ====================

def generate_gt_dynamic(poly, start_cfg, end_cfg, steps=150):
    poly.set_config(start_cfg); sv = poly.get_global_vertices()
    poly.set_config(end_cfg);   ev = poly.get_global_vertices()

    all_v = sv + ev
    xs = [v[0] for v in all_v]; ys = [v[1] for v in all_v]
    cx = (min(xs) + max(xs)) / 2; cy = (min(ys) + max(ys)) / 2
    ws = max(max(xs) - min(xs), max(ys) - min(ys))
    sf = (IMAGE_SIZE * TARGET_OBJECT_RATIO) / (ws + 1e-6)

    start_mask = polygon_to_mask_dynamic(sv, cx, cy, sf)
    end_mask   = polygon_to_mask_dynamic(ev, cx, cy, sf)

    swept = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    for i in range(steps + 1):
        t = i / steps
        c = Config(start_cfg.x + t*(end_cfg.x - start_cfg.x),
                   start_cfg.y + t*(end_cfg.y - start_cfg.y),
                   start_cfg.theta + t*(end_cfg.theta - start_cfg.theta))
        poly.set_config(c)
        swept = np.maximum(swept, polygon_to_mask_dynamic(
            poly.get_global_vertices(), cx, cy, sf))

    return {'start': start_mask, 'end': end_mask, 'swept': swept,
            'cx': cx, 'cy': cy, 'sf': sf, 'ws': ws}


def generate_gt_fixed(poly, start_cfg, end_cfg, steps=150):
    poly.set_config(start_cfg); start_mask = polygon_to_mask_fixed(poly.get_global_vertices())
    poly.set_config(end_cfg);   end_mask   = polygon_to_mask_fixed(poly.get_global_vertices())

    swept = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    for i in range(steps + 1):
        t = i / steps
        c = Config(start_cfg.x + t*(end_cfg.x - start_cfg.x),
                   start_cfg.y + t*(end_cfg.y - start_cfg.y),
                   start_cfg.theta + t*(end_cfg.theta - start_cfg.theta))
        poly.set_config(c)
        swept = np.maximum(swept, polygon_to_mask_fixed(poly.get_global_vertices()))

    return {'start': start_mask, 'end': end_mask, 'swept': swept}


# ==================== Model Prediction (same as d.py) ====================

def predict_proposed(model, poly, start_cfg, end_cfg, device):
    poly.set_config(start_cfg); sv = poly.get_global_vertices()
    poly.set_config(end_cfg);   ev = poly.get_global_vertices()

    all_v = sv + ev
    xs = [v[0] for v in all_v]; ys = [v[1] for v in all_v]
    cx = (min(xs) + max(xs)) / 2; cy = (min(ys) + max(ys)) / 2
    ws = max(max(xs) - min(xs), max(ys) - min(ys))
    sf = (IMAGE_SIZE * TARGET_OBJECT_RATIO) / (ws + 1e-6)

    start_mask = polygon_to_mask_dynamic(sv, cx, cy, sf)
    end_mask   = polygon_to_mask_dynamic(ev, cx, cy, sf)

    inp = torch.stack([torch.FloatTensor(start_mask),
                       torch.FloatTensor(end_mask)]).unsqueeze(0).to(device)

    dx = end_cfg.x - start_cfg.x
    dy = end_cfg.y - start_cfg.y
    dth = np.arctan2(np.sin(end_cfg.theta - start_cfg.theta),
                     np.cos(end_cfg.theta - start_cfg.theta))
    bbox_size = max(max(xs) - min(xs), max(ys) - min(ys))
    motion = torch.FloatTensor([dx/(bbox_size+1e-6), dy/(bbox_size+1e-6),
                                dth/np.pi]).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(inp, motion).squeeze().cpu().numpy()
    return pred


def predict_noscale(model, poly, start_cfg, end_cfg, device):
    poly.set_config(start_cfg); start_mask = polygon_to_mask_fixed(poly.get_global_vertices())
    poly.set_config(end_cfg);   end_mask   = polygon_to_mask_fixed(poly.get_global_vertices())

    inp = torch.stack([torch.FloatTensor(start_mask),
                       torch.FloatTensor(end_mask)]).unsqueeze(0).to(device)

    dx = end_cfg.x - start_cfg.x
    dy = end_cfg.y - start_cfg.y
    dth = np.arctan2(np.sin(end_cfg.theta - start_cfg.theta),
                     np.cos(end_cfg.theta - start_cfg.theta))
    motion = torch.FloatTensor([dx/FIXED_WS_RANGE, dy/FIXED_WS_RANGE,
                                dth/np.pi]).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(inp, motion).squeeze().cpu().numpy()
    return pred


# ==================== Metrics ====================

def compute_iou(gt, pred, threshold=0.5):
    p = (pred > threshold).astype(np.float32)
    g = gt.astype(np.float32)
    tp = (p * g).sum()
    union = p.sum() + g.sum() - tp
    return float((tp + 1e-6) / (union + 1e-6))


def remap_noscale_to_dynamic(pred_n, cx, cy, sf):
    """Remap NoScale prediction (fixed coords) to dynamic scaling view.

    For each pixel (px, py) in dynamic view, compute its world coordinate,
    then find where that world coordinate maps in the fixed coordinate image.
    """
    # Build remap tables
    py_arr, px_arr = np.mgrid[0:IMAGE_SIZE, 0:IMAGE_SIZE].astype(np.float32)
    # Dynamic view: pixel -> world
    wx = cx + (px_arr - IMAGE_SIZE / 2) / sf
    wy = cy - (py_arr - IMAGE_SIZE / 2) / sf
    # World -> fixed pixel
    map_x = ((wx - FIXED_WS_MIN) / FIXED_WS_RANGE * (IMAGE_SIZE - 1)).astype(np.float32)
    map_y = ((IMAGE_SIZE - 1) - (wy - FIXED_WS_MIN) / FIXED_WS_RANGE * (IMAGE_SIZE - 1)).astype(np.float32)

    return cv2.remap(pred_n.astype(np.float32), map_x, map_y,
                     cv2.INTER_NEAREST, borderValue=0)


# ==================== Visualization ====================

def make_overlay(gt_mask, pred_bin):
    """Overlay GT and prediction with unified colors.
    White=TP, Red=FP, Cyan=FN."""
    g = gt_mask.astype(np.uint8)
    p = pred_bin.astype(np.uint8)
    tp = g & p; fp = p & (~g & 1); fn = g & (~p & 1)
    img = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    # TP = white (BGR 255,255,255)
    img[..., 0] += tp * 255; img[..., 1] += tp * 255; img[..., 2] += tp * 255
    # FP = red (BGR 0,0,255)
    img[..., 2] += fp * 255
    # FN = cyan (BGR 255,255,0)
    img[..., 0] += fn * 255; img[..., 1] += fn * 255
    return img


def save_single_image(r, out_path):
    """Save one image for a single distance case.
    Row 1: Start | Proposed | Proposed+GT
    Row 2: End   | NoScale  | NoScale+GT
    """
    cell = 256
    cols = 3
    rows = 2
    pad = 4
    header_h = 50
    col_header_h = 25
    legend_h = 30

    total_w = cols * (cell + pad) + pad
    total_h = header_h + col_header_h + cell + pad + col_header_h + cell + legend_h

    img = np.ones((total_h, total_w, 3), dtype=np.uint8) * 240

    # Title
    dist = r['dist']
    iou_p = r['iou_p']; iou_n = r['iou_n']; gap = iou_p - iou_n
    sc = r['start_cfg']; ec = r['end_cfg']
    cv2.putText(img,
                f"Motion: {dist:.0f}px  |  Proposed IoU: {iou_p:.3f}  "
                f"NoScale IoU: {iou_n:.3f}  Gap: {gap:+.3f}",
                (pad, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.putText(img,
                f"Start: ({sc.x:.0f}, {sc.y:.0f}, {math.degrees(sc.theta):.0f}deg)  "
                f"End: ({ec.x:.0f}, {ec.y:.0f}, {math.degrees(ec.theta):.0f}deg)",
                (pad, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)

    # Column headers — overlay headers in bold red
    row1_labels = ["Start", "Proposed", "Proposed + GT"]
    row1_styles = [(60, 60, 60, 1), (60, 60, 60, 1), (0, 0, 220, 2)]
    for ci, (cl, (b, g, rv, th)) in enumerate(zip(row1_labels, row1_styles)):
        cx = ci * (cell + pad) + pad + cell // 2
        tw = cv2.getTextSize(cl, cv2.FONT_HERSHEY_SIMPLEX, 0.5, th)[0][0]
        cv2.putText(img, cl, (cx - tw // 2, header_h + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (b, g, rv), th)

    # Prepare masks
    gt_dyn = r['gt_dyn']
    start_m = (gt_dyn['start'] * 255).astype(np.uint8)
    end_m   = (gt_dyn['end'] * 255).astype(np.uint8)

    pred_p_bin = (r['pred_p'] > 0.5).astype(np.uint8)
    pred_n_bin = (r['pred_n'] > 0.5).astype(np.uint8)
    proposed_m = (pred_p_bin * 255).astype(np.uint8)
    noscale_m  = (pred_n_bin * 255).astype(np.uint8)

    ovl_p = make_overlay(gt_dyn['swept'], pred_p_bin)
    ovl_n = make_overlay(gt_dyn['swept'], pred_n_bin)

    # Row 1 panels: Start | Proposed | Proposed+GT
    ry1 = header_h + col_header_h
    for ci, panel in enumerate([start_m, proposed_m, ovl_p]):
        px = ci * (cell + pad) + pad
        if panel.ndim == 2:
            panel = cv2.cvtColor(panel, cv2.COLOR_GRAY2BGR)
        panel_up = cv2.resize(panel, (cell, cell), interpolation=cv2.INTER_NEAREST)
        img[ry1:ry1+cell, px:px+cell] = panel_up
        cv2.rectangle(img, (px, ry1), (px+cell-1, ry1+cell-1), (150, 150, 150), 1)

    # Row 2 headers — overlay header in bold red
    row2_labels = ["End", "NoScale", "NoScale + GT"]
    row2_styles = [(60, 60, 60, 1), (60, 60, 60, 1), (0, 0, 220, 2)]
    for ci, (cl, (b, g, rv, th)) in enumerate(zip(row2_labels, row2_styles)):
        cx = ci * (cell + pad) + pad + cell // 2
        tw = cv2.getTextSize(cl, cv2.FONT_HERSHEY_SIMPLEX, 0.5, th)[0][0]
        cv2.putText(img, cl, (cx - tw // 2, ry1 + cell + col_header_h - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (b, g, rv), th)

    # Row 2 panels: End | NoScale | NoScale+GT
    ry2_panel = ry1 + cell + col_header_h
    for ci, panel in enumerate([end_m, noscale_m, ovl_n]):
        px = ci * (cell + pad) + pad
        if panel.ndim == 2:
            panel = cv2.cvtColor(panel, cv2.COLOR_GRAY2BGR)
        panel_up = cv2.resize(panel, (cell, cell), interpolation=cv2.INTER_NEAREST)
        img[ry2_panel:ry2_panel+cell, px:px+cell] = panel_up
        cv2.rectangle(img, (px, ry2_panel), (px+cell-1, ry2_panel+cell-1), (150, 150, 150), 1)

    # Legend
    ly = ry2_panel + cell + 5
    cv2.putText(img, "Overlay:  White=TP (correct)   Red=FP (over-predict)   Cyan=FN (missed)",
                (pad, ly + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 80, 80), 1)

    cv2.imwrite(out_path, img)
    print(f"  Saved: {out_path}")


# ==================== Test Cases ====================

def get_image_cases():
    """Triangle at target distances matching stat brackets:
    ~200, ~600, ~1200, ~1800, ~2200, ~2500 px.
    Triangle scale 3.0, radius ~180."""
    s = 3.0
    Tri = [(x*s, y*s) for x, y in [(0, 60), (-52, -30), (52, -30)]]
    return Tri, [
        # ~200px
        ("200px",  Config(400, 500, 0),                        Config(600, 500, math.radians(15))),
        # ~600px
        ("600px",  Config(200, 500, math.radians(10)),          Config(800, 500, math.radians(-30))),
        # ~1200px
        ("1200px", Config(-100, 500, math.radians(15)),         Config(1100, 500, math.radians(-50))),
        # ~1800px  (diagonal: 1273 per axis)
        ("1800px", Config(-200, -200, math.radians(20)),        Config(1073, 1073, math.radians(-60))),
        # ~2200px  (diagonal: 1556 per axis)
        ("2200px", Config(-300, -300, math.radians(10)),        Config(1256, 1256, math.radians(-80))),
        # ~2500px  (diagonal: 1768 per axis)
        ("2500px", Config(-384, -384, math.radians(0)),         Config(1384, 1384, math.radians(150))),
    ]


def get_stat_cases():
    """Generate random test cases: 3 shapes x N configs per distance bracket.
    Returns list of (label, [(verts, start_cfg, end_cfg), ...])."""
    s = 2.0
    shapes = [
        ("L", [(-53.17*s, 81.17*s), (-70.17*s, -47.83*s), (94.83*s, -63.83*s),
               (90.83*s, -30.83*s), (-29.17*s, -12.83*s), (-33.17*s, -74.17*s)]),
        ("T", [(x*s, y*s) for x, y in [(-60,40),(-60,20),(-20,20),(-20,-60),(20,-60),(20,20),(60,20),(60,40)]]),
        ("Tri", [(x*s, y*s) for x, y in [(0,60),(-52,-30),(52,-30)]]),
    ]

    distance_brackets = [
        ("~200px",  100,  300),
        ("~600px",  400,  800),
        ("~1200px", 1000, 1400),
        ("~1800px", 1600, 2000),
        ("~2200px", 2000, 2400),
        ("~2500px", 2200, 2600),
    ]

    N_PER_SHAPE = 10
    rng = np.random.RandomState(42)
    WS_LO, WS_HI = -500.0, 1500.0

    groups = []
    for label, d_min, d_max in distance_brackets:
        cases = []
        for _, verts in shapes:
            count = 0
            for _ in range(5000):
                if count >= N_PER_SHAPE:
                    break
                target = rng.uniform(d_min, d_max)
                x0 = rng.uniform(WS_LO, WS_HI)
                y0 = rng.uniform(WS_LO, WS_HI)
                theta0 = rng.uniform(0, 2 * math.pi)
                angle = rng.uniform(0, 2 * math.pi)
                x1 = x0 + target * math.cos(angle)
                y1 = y0 + target * math.sin(angle)
                theta1 = theta0 + rng.uniform(-math.pi, math.pi)
                if WS_LO <= x1 <= WS_HI and WS_LO <= y1 <= WS_HI:
                    cases.append((verts,
                                  Config(x0, y0, theta0),
                                  Config(x1, y1, theta1)))
                    count += 1
        groups.append((label, cases))

    return groups


# ==================== Main ====================

def main():
    parser = argparse.ArgumentParser(description="Ablation 2 non-interactive test")
    parser.add_argument('--out', default=None, help="Output directory (default: ablation2_t2_results/)")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(script_dir, 'ablation2_model')
    out_dir = args.out or os.path.join(script_dir, 'ablation2_t2_results')
    os.makedirs(out_dir, exist_ok=True)

    proposed_path = os.path.join(model_dir, 'best_proposed_(with_scaling).pth')
    noscale_path  = os.path.join(model_dir, 'best_no_scaling.pth')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load models
    model_p = SimpleUNetEd7(in_channels=2).to(device)
    ckpt = torch.load(proposed_path, map_location=device, weights_only=False)
    model_p.load_state_dict(ckpt['model_state_dict'])
    model_p.eval()
    print(f"Proposed loaded (Val IoU: {ckpt.get('val_iou', 'N/A'):.4f})")

    model_n = SimpleUNetEd7(in_channels=2).to(device)
    ckpt = torch.load(noscale_path, map_location=device, weights_only=False)
    model_n.load_state_dict(ckpt['model_state_dict'])
    model_n.eval()
    print(f"NoScale  loaded (Val IoU: {ckpt.get('val_iou', 'N/A'):.4f})")

    # Warmup
    with torch.no_grad():
        dummy = torch.randn(1, 2, 128, 128).to(device)
        dummy_m = torch.randn(1, 3).to(device)
        model_p(dummy, dummy_m); model_n(dummy, dummy_m)

    # ---- Statistical test (3 shapes × 10 configs per distance) ----
    stat_groups = get_stat_cases()

    print(f"\n{'='*65}")
    print(f"  {'Distance':<12} {'N':>4}  {'Proposed':>10} {'NoScale':>10} {'Gap':>8}")
    print(f"  {'-'*55}")

    for label, cases in stat_groups:
        ious_p = []; ious_n = []
        for verts, start_cfg, end_cfg in cases:
            poly = Polygon(verts)
            gt_dyn = generate_gt_dynamic(poly, start_cfg, end_cfg)
            gt_fix = generate_gt_fixed(poly, start_cfg, end_cfg)
            pred_p = predict_proposed(model_p, poly, start_cfg, end_cfg, device)
            pred_n = predict_noscale(model_n, poly, start_cfg, end_cfg, device)
            ious_p.append(compute_iou(gt_dyn['swept'], pred_p))
            ious_n.append(compute_iou(gt_fix['swept'], pred_n))
        avg_p = np.mean(ious_p); avg_n = np.mean(ious_n)
        print(f"  {label:<12} {len(cases):>4}  {avg_p:>10.4f} {avg_n:>10.4f} {avg_p-avg_n:>+8.4f}")

    print(f"{'='*65}")

    # ---- Image test (single L-shape, 6 separate images) ----
    img_verts, img_cases = get_image_cases()

    print(f"\nImage cases (Triangle, {len(img_cases)} distances):")
    for i, (label, start_cfg, end_cfg) in enumerate(img_cases):
        poly = Polygon(img_verts)

        gt_dyn = generate_gt_dynamic(poly, start_cfg, end_cfg)
        gt_fix = generate_gt_fixed(poly, start_cfg, end_cfg)

        pred_p = predict_proposed(model_p, poly, start_cfg, end_cfg, device)
        pred_n = predict_noscale(model_n, poly, start_cfg, end_cfg, device)

        iou_p = compute_iou(gt_dyn['swept'], pred_p)
        iou_n = compute_iou(gt_fix['swept'], pred_n)
        dist = math.sqrt((end_cfg.x - start_cfg.x)**2 + (end_cfg.y - start_cfg.y)**2)

        # Remap NoScale prediction to dynamic scaling view for visualization
        pred_n_dyn = remap_noscale_to_dynamic(
            pred_n, gt_dyn['cx'], gt_dyn['cy'], gt_dyn['sf'])

        r = {
            'dist': dist, 'iou_p': iou_p, 'iou_n': iou_n,
            'start_cfg': start_cfg, 'end_cfg': end_cfg,
            'gt_dyn': gt_dyn,
            'pred_p': pred_p,
            'pred_n': pred_n_dyn,
        }

        print(f"  [{i+1}/{len(img_cases)}] ~{label}  dist={dist:.0f}px  P:{iou_p:.4f}  N:{iou_n:.4f}  gap:{iou_p-iou_n:+.4f}")
        save_single_image(r, os.path.join(out_dir, f"motion_{label}.png"))

    print(f"\nAll results saved to: {out_dir}")


if __name__ == '__main__':
    main()
