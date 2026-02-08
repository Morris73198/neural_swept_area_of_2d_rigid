"""
Ablation 2 - Test: Scale & Motion Generalization
==================================================
載入 ablation2_train.py 訓練好的兩個模型，進行泛化測試。

前置：
    python ablation2_GD_no_scale.py   (生成資料集)
    python ablation2_train.py          (訓練模型)

輸出：
  - Table 5: 物體尺度泛化
  - Table 6: 運動幅度泛化
  - ablation2_test_results.json

Usage:
    python ablation2_test.py
"""

import torch
import torch.nn as nn
import numpy as np
import os
import sys
import cv2
import json
from dataclasses import dataclass
from typing import List, Tuple
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'edition7'))
from train_swept_area_net_ed7 import SimpleUNetEd7

# ==================== Config ====================

SEED = 42
IMAGE_SIZE = 128
TARGET_OBJECT_RATIO = 0.6
FIXED_WS_MIN = -500.0
FIXED_WS_MAX = 1500.0
FIXED_WS_RANGE = FIXED_WS_MAX - FIXED_WS_MIN
N_TEST = 200  # samples per condition


# ==================== Geometry ====================

@dataclass
class Config:
    x: float; y: float; theta: float


class Polygon:
    def __init__(self, x, y, theta, vertices):
        self.x = x; self.y = y; self.theta = theta; self.vertices = vertices
    def get_global_vertices(self):
        c, s = np.cos(self.theta), np.sin(self.theta)
        return [(self.x + vx*c - vy*s, self.y + vx*s + vy*c) for vx, vy in self.vertices]
    def set_config(self, cfg):
        self.x = cfg.x; self.y = cfg.y; self.theta = cfg.theta


class ShapeLibrary:
    @staticmethod
    def get_L_shape(s=1.0):
        b = [(-53.17,81.17),(-70.17,-47.83),(94.83,-63.83),(90.83,-30.83),(-29.17,-12.83),(-33.17,-74.17)]
        return [(x*s,y*s) for x,y in b]
    @staticmethod
    def get_T_shape(s=1.0):
        b = [(-60,40),(-60,20),(-20,20),(-20,-60),(20,-60),(20,20),(60,20),(60,40)]
        return [(x*s,y*s) for x,y in b]
    @staticmethod
    def get_U_shape(s=1.0):
        b = [(-50,60),(-50,-60),(-30,-60),(-30,40),(30,40),(30,-60),(50,-60),(50,60)]
        return [(x*s,y*s) for x,y in b]
    @staticmethod
    def get_rectangle(s=1.0, aspect=2.0):
        w = 50*s; h = w/aspect
        return [(-w,-h),(-w,h),(w,h),(w,-h)]
    @staticmethod
    def get_triangle(s=1.0):
        b = [(0,60),(-52,-30),(52,-30)]
        return [(x*s,y*s) for x,y in b]


def fill_poly(mask, pv):
    if len(pv) < 3: return mask
    cv2.fillPoly(mask, [np.array(pv, dtype=np.int32)], 1)
    return mask


# ==================== Sample generation ====================

def make_sample_dynamic(poly, start_cfg, end_cfg, dist):
    poly.set_config(start_cfg); sv = poly.get_global_vertices()
    poly.set_config(end_cfg);   ev = poly.get_global_vertices()
    all_v = sv + ev
    xs = [v[0] for v in all_v]; ys = [v[1] for v in all_v]
    cx = (min(xs)+max(xs))/2; cy = (min(ys)+max(ys))/2
    ws = max(max(xs)-min(xs), max(ys)-min(ys))
    sf = (IMAGE_SIZE * TARGET_OBJECT_RATIO) / (ws + 1e-6)

    def to_mask(vertices):
        m = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
        pv = [(np.clip(int(IMAGE_SIZE/2+(x-cx)*sf),0,IMAGE_SIZE-1),
               np.clip(int(IMAGE_SIZE/2-(y-cy)*sf),0,IMAGE_SIZE-1)) for x,y in vertices]
        return fill_poly(m, pv)

    sm = to_mask(sv); em = to_mask(ev)
    steps = max(50, min(200, int(dist/5)))
    swept = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    for s in range(steps+1):
        t = s/steps
        c = Config(start_cfg.x+t*(end_cfg.x-start_cfg.x),
                   start_cfg.y+t*(end_cfg.y-start_cfg.y),
                   start_cfg.theta+t*(end_cfg.theta-start_cfg.theta))
        poly.set_config(c)
        swept = np.maximum(swept, to_mask(poly.get_global_vertices()))

    dx = end_cfg.x-start_cfg.x; dy = end_cfg.y-start_cfg.y
    dth = np.arctan2(np.sin(end_cfg.theta-start_cfg.theta), np.cos(end_cfg.theta-start_cfg.theta))
    dp = np.array([dx/(ws+1e-6), dy/(ws+1e-6), dth/np.pi], dtype=np.float32)
    return {'input': np.stack([sm.astype(np.float32), em.astype(np.float32)]),
            'motion': dp, 'target': swept.astype(np.float32)}


def make_sample_fixed(poly, start_cfg, end_cfg, dist):
    def to_mask(vertices):
        m = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
        pv = [(np.clip(int((x-FIXED_WS_MIN)/FIXED_WS_RANGE*(IMAGE_SIZE-1)),0,IMAGE_SIZE-1),
               np.clip(int((IMAGE_SIZE-1)-(y-FIXED_WS_MIN)/FIXED_WS_RANGE*(IMAGE_SIZE-1)),0,IMAGE_SIZE-1))
              for x,y in vertices]
        return fill_poly(m, pv)

    poly.set_config(start_cfg); sm = to_mask(poly.get_global_vertices())
    poly.set_config(end_cfg);   em = to_mask(poly.get_global_vertices())

    steps = max(50, min(200, int(dist/5)))
    swept = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    for s in range(steps+1):
        t = s/steps
        c = Config(start_cfg.x+t*(end_cfg.x-start_cfg.x),
                   start_cfg.y+t*(end_cfg.y-start_cfg.y),
                   start_cfg.theta+t*(end_cfg.theta-start_cfg.theta))
        poly.set_config(c)
        swept = np.maximum(swept, to_mask(poly.get_global_vertices()))

    dx = end_cfg.x-start_cfg.x; dy = end_cfg.y-start_cfg.y
    dth = np.arctan2(np.sin(end_cfg.theta-start_cfg.theta), np.cos(end_cfg.theta-start_cfg.theta))
    dp = np.array([dx/FIXED_WS_RANGE, dy/FIXED_WS_RANGE, dth/np.pi], dtype=np.float32)
    return {'input': np.stack([sm.astype(np.float32), em.astype(np.float32)]),
            'motion': dp, 'target': swept.astype(np.float32)}


def generate_test_samples(shape_lib, object_scale, motion_dist, n=N_TEST):
    """Generate paired test samples at given scale & motion."""
    samples_dyn, samples_fix = [], []
    for _ in range(n):
        name = np.random.choice(['L','T','U','rectangle','triangle'])
        if name == 'L':         verts = shape_lib.get_L_shape(object_scale)
        elif name == 'T':       verts = shape_lib.get_T_shape(object_scale)
        elif name == 'U':       verts = shape_lib.get_U_shape(object_scale)
        elif name == 'rectangle':
            verts = shape_lib.get_rectangle(object_scale, np.random.uniform(1.5,3.5))
        else:                   verts = shape_lib.get_triangle(object_scale)

        x0 = np.random.uniform(200,800); y0 = np.random.uniform(200,800)
        th0 = np.random.uniform(0, 2*np.pi)
        d = np.random.uniform(0, 2*np.pi)
        x1 = x0 + motion_dist*np.cos(d)
        y1 = y0 + motion_dist*np.sin(d)
        th1 = th0 + np.random.uniform(-np.pi/2, np.pi/2)
        sc = Config(x0,y0,th0); ec = Config(x1,y1,th1)

        poly = Polygon(0,0,0,verts)
        samples_dyn.append(make_sample_dynamic(poly, sc, ec, motion_dist))
        samples_fix.append(make_sample_fixed(poly, sc, ec, motion_dist))
    return samples_dyn, samples_fix


# ==================== Evaluation ====================

def calc_iou(pred, target, threshold=0.5):
    p = (pred > threshold).float()
    inter = (p * target).sum()
    union = p.sum() + target.sum() - inter
    return ((inter + 1e-6) / (union + 1e-6)).item()


def eval_model(model, samples, device):
    model.eval()
    ious = []
    with torch.no_grad():
        for s in samples:
            inp = torch.FloatTensor(s['input']).unsqueeze(0).to(device)
            mot = torch.FloatTensor(s['motion']).unsqueeze(0).to(device)
            tgt = torch.FloatTensor(s['target']).unsqueeze(0).unsqueeze(0).to(device)
            out = model(inp, mot)
            ious.append(calc_iou(out, tgt))
    return float(np.mean(ious))


# ==================== Main ====================

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(script_dir, 'ablation2_model')

    path_proposed = os.path.join(model_dir, 'best_proposed_(with_scaling).pth')
    path_noscale  = os.path.join(model_dir, 'best_no_scaling.pth')

    for p, label in [(path_proposed, 'Proposed'), (path_noscale, 'No Scaling')]:
        if not os.path.exists(p):
            print(f"ERROR: {label} model not found: {p}")
            print("Please run: python ablation2_train.py")
            sys.exit(1)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load models
    model_proposed = SimpleUNetEd7(in_channels=2).to(device)
    ckpt = torch.load(path_proposed, map_location=device, weights_only=False)
    model_proposed.load_state_dict(ckpt['model_state_dict'])
    print(f"Proposed model loaded (Val IoU: {ckpt['val_iou']:.6f})")

    model_noscale = SimpleUNetEd7(in_channels=2).to(device)
    ckpt = torch.load(path_noscale, map_location=device, weights_only=False)
    model_noscale.load_state_dict(ckpt['model_state_dict'])
    print(f"No Scaling model loaded (Val IoU: {ckpt['val_iou']:.6f})")

    shape_lib = ShapeLibrary()

    # ---- Table 5: Scale generalization (fixed medium motion ~350 px) ----
    print("\n" + "=" * 75)
    print("  Table 5: Scale Generalization (fixed motion ~350 px)")
    print("=" * 75)
    print(f"  {'Scale':<14} {'Factor':>6} {'Dist':>10} {'Proposed IoU':>13} {'Ablation IoU':>13} {'Gap':>8}")
    print("  " + "-" * 70)

    scale_tests = [
        ('Small',      0.5, 'In'),
        ('Standard',   1.0, 'In'),
        ('Large',      2.0, 'Boundary'),
        ('Very Large', 3.0, 'Out'),
    ]
    table5 = []
    for label, scale, dist_label in scale_tests:
        np.random.seed(SEED)
        s_dyn, s_fix = generate_test_samples(shape_lib, object_scale=scale, motion_dist=350.0)
        iou_p = eval_model(model_proposed, s_dyn, device)
        iou_n = eval_model(model_noscale, s_fix, device)
        gap = iou_p - iou_n
        table5.append({'label': label, 'scale': scale, 'training_dist': dist_label,
                       'proposed_iou': iou_p, 'ablation_iou': iou_n, 'gap': gap})
        print(f"  {label:<14} {scale:>6.1f} {dist_label:>10} {iou_p:>13.4f} {iou_n:>13.4f} {gap:>+8.4f}")

    # ---- Table 6: Motion generalization (fixed standard scale 1.0) ----
    print(f"\n{'='*75}")
    print("  Table 6: Motion Generalization (fixed scale 1.0)")
    print("=" * 75)
    print(f"  {'Motion':<14} {'~px':>6} {'Dist':>10} {'Proposed IoU':>13} {'Ablation IoU':>13} {'Gap':>8}")
    print("  " + "-" * 70)

    motion_tests = [
        ('Small',      200.0, 'In'),
        ('Medium',     350.0, 'In'),
        ('Large',      500.0, 'Out'),
        ('Very Large', 650.0, 'Out'),
    ]
    table6 = []
    for label, motion_px, dist_label in motion_tests:
        np.random.seed(SEED)
        s_dyn, s_fix = generate_test_samples(shape_lib, object_scale=1.0, motion_dist=motion_px)
        iou_p = eval_model(model_proposed, s_dyn, device)
        iou_n = eval_model(model_noscale, s_fix, device)
        gap = iou_p - iou_n
        table6.append({'label': label, 'motion_px': motion_px, 'training_dist': dist_label,
                       'proposed_iou': iou_p, 'ablation_iou': iou_n, 'gap': gap})
        print(f"  {label:<14} {motion_px:>6.0f} {dist_label:>10} {iou_p:>13.4f} {iou_n:>13.4f} {gap:>+8.4f}")

    # ---- Save JSON ----
    json_path = os.path.join(script_dir, 'ablation2_test_results.json')
    output = {
        'timestamp': datetime.now().isoformat(),
        'n_test_per_condition': N_TEST,
        'seed': SEED,
        'table5_scale': table5,
        'table6_motion': table6,
    }
    with open(json_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved: {json_path}")


if __name__ == '__main__':
    main()
