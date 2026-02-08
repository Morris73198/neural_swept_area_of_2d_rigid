"""
Ablation 2 - Dataset Generation: Dynamic Scaling vs No Scaling
===============================================================
用同一個 seed 同時生成配對的兩份資料集：
  - dataset_ablation2_dynamic/   (Dynamic Scaling, 同 Ed5 方式)
  - dataset_ablation2_no_scaling/ (Fixed Coordinate, 無動態縮放)

每個 sample 的形狀、運動完全相同，僅座標映射方式不同。

Usage:
    python ablation2_GD_no_scale.py
"""

import numpy as np
import os
import cv2
from dataclasses import dataclass
from typing import List, Tuple
from tqdm import tqdm

# ==================== Config ====================

SEED = 42
N_SAMPLES = 20000
IMAGE_SIZE = 128
TARGET_OBJECT_RATIO = 0.6

# Fixed coordinate workspace
FIXED_WS_MIN = -500.0
FIXED_WS_MAX = 1500.0
FIXED_WS_RANGE = FIXED_WS_MAX - FIXED_WS_MIN  # 2000

DIFFICULTY_DIST = {'easy': 0.2, 'medium': 0.5, 'hard': 0.3}


# ==================== Geometry ====================

@dataclass
class Config:
    x: float
    y: float
    theta: float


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
    def get_L_shape(scale=1.0):
        base = [(-53.17,81.17),(-70.17,-47.83),(94.83,-63.83),(90.83,-30.83),(-29.17,-12.83),(-33.17,-74.17)]
        return [(x*scale, y*scale) for x, y in base]
    @staticmethod
    def get_T_shape(scale=1.0):
        base = [(-60,40),(-60,20),(-20,20),(-20,-60),(20,-60),(20,20),(60,20),(60,40)]
        return [(x*scale, y*scale) for x, y in base]
    @staticmethod
    def get_U_shape(scale=1.0):
        base = [(-50,60),(-50,-60),(-30,-60),(-30,40),(30,40),(30,-60),(50,-60),(50,60)]
        return [(x*scale, y*scale) for x, y in base]
    @staticmethod
    def get_rectangle(scale=1.0, aspect=2.0):
        w = 50*scale; h = w/aspect
        return [(-w,-h),(-w,h),(w,h),(w,-h)]
    @staticmethod
    def get_triangle(scale=1.0):
        base = [(0,60),(-52,-30),(52,-30)]
        return [(x*scale, y*scale) for x, y in base]


# ==================== Mask Generation ====================

def fill_polygon(mask, pixel_vertices):
    if len(pixel_vertices) < 3:
        return mask
    pts = np.array(pixel_vertices, dtype=np.int32)
    cv2.fillPoly(mask, [pts], 1)
    return mask


def vertices_to_mask_dynamic(vertices, center_x, center_y, scale_factor):
    """Dynamic scaling: center on combined bbox, scale to fill ~60%."""
    mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    px_v = []
    for x, y in vertices:
        px = int(IMAGE_SIZE / 2 + (x - center_x) * scale_factor)
        py = int(IMAGE_SIZE / 2 - (y - center_y) * scale_factor)
        px_v.append((np.clip(px, 0, IMAGE_SIZE-1), np.clip(py, 0, IMAGE_SIZE-1)))
    return fill_polygon(mask, px_v)


def vertices_to_mask_fixed(vertices):
    """Fixed coordinate: map world coords to pixel with fixed workspace."""
    mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    px_v = []
    for x, y in vertices:
        px = int((x - FIXED_WS_MIN) / FIXED_WS_RANGE * (IMAGE_SIZE - 1))
        py = int((IMAGE_SIZE - 1) - (y - FIXED_WS_MIN) / FIXED_WS_RANGE * (IMAGE_SIZE - 1))
        px_v.append((np.clip(px, 0, IMAGE_SIZE-1), np.clip(py, 0, IMAGE_SIZE-1)))
    return fill_polygon(mask, px_v)


# ==================== Sampling ====================

def sample_shape(shape_lib, difficulty='medium'):
    if difficulty == 'easy':
        shapes = ['L', 'rectangle', 'triangle']; scale_range = (0.8, 1.2)
    elif difficulty == 'medium':
        shapes = ['L', 'T', 'U', 'rectangle', 'triangle']; scale_range = (0.5, 2.0)
    else:
        shapes = ['L', 'T', 'U', 'rectangle', 'triangle']; scale_range = (0.1, 10.0)

    name = np.random.choice(shapes)
    scale = np.random.uniform(*scale_range)

    if name == 'L':         verts = shape_lib.get_L_shape(scale)
    elif name == 'T':       verts = shape_lib.get_T_shape(scale)
    elif name == 'U':       verts = shape_lib.get_U_shape(scale)
    elif name == 'rectangle':
        aspect = np.random.uniform(1.5, 3.5)
        verts = shape_lib.get_rectangle(scale, aspect)
    else:                   verts = shape_lib.get_triangle(scale)
    return verts, name, scale


def sample_motion():
    x0 = np.random.uniform(100, 900)
    y0 = np.random.uniform(100, 900)
    theta0 = np.random.uniform(0, 2 * np.pi)

    dist = np.random.choice([
        np.random.uniform(10, 100),
        np.random.uniform(100, 300),
        np.random.uniform(300, 600),
        np.random.uniform(600, 1000),
        np.random.uniform(1000, 3000),
    ], p=[0.2, 0.2, 0.3, 0.2, 0.1])

    direction = np.random.uniform(0, 2 * np.pi)
    x1 = np.clip(x0 + dist * np.cos(direction), -2000, 3000)
    y1 = np.clip(y0 + dist * np.sin(direction), -2000, 3000)
    theta1 = theta0 + np.random.uniform(-np.pi, np.pi)

    return Config(x0, y0, theta0), Config(x1, y1, theta1), dist


# ==================== Main Generation ====================

def generate_pair(poly, start_cfg, end_cfg, dist, verts):
    """Generate one paired sample: dynamic + fixed, from the same shape & motion."""

    # --- Common: get global vertices at start/end, interpolation configs ---
    poly.set_config(start_cfg)
    sv = poly.get_global_vertices()
    poly.set_config(end_cfg)
    ev = poly.get_global_vertices()

    steps = max(50, min(200, int(dist / 5)))

    interp_vertices = []
    for s in range(steps + 1):
        t = s / steps
        cfg = Config(
            start_cfg.x + t * (end_cfg.x - start_cfg.x),
            start_cfg.y + t * (end_cfg.y - start_cfg.y),
            start_cfg.theta + t * (end_cfg.theta - start_cfg.theta),
        )
        poly.set_config(cfg)
        interp_vertices.append(poly.get_global_vertices())

    dx = end_cfg.x - start_cfg.x
    dy = end_cfg.y - start_cfg.y
    dtheta = np.arctan2(np.sin(end_cfg.theta - start_cfg.theta),
                        np.cos(end_cfg.theta - start_cfg.theta))

    # --- Dynamic scaling ---
    all_v = sv + ev
    xs = [v[0] for v in all_v]; ys = [v[1] for v in all_v]
    cx = (min(xs) + max(xs)) / 2; cy = (min(ys) + max(ys)) / 2
    world_size = max(max(xs) - min(xs), max(ys) - min(ys))
    sf = (IMAGE_SIZE * TARGET_OBJECT_RATIO) / (world_size + 1e-6)

    dyn_start = vertices_to_mask_dynamic(sv, cx, cy, sf)
    dyn_end   = vertices_to_mask_dynamic(ev, cx, cy, sf)
    dyn_swept = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    for iv in interp_vertices:
        dyn_swept = np.maximum(dyn_swept, vertices_to_mask_dynamic(iv, cx, cy, sf))
    dyn_delta = np.array([dx / (world_size + 1e-6),
                          dy / (world_size + 1e-6),
                          dtheta / np.pi], dtype=np.float32)

    # --- Fixed coordinate ---
    fix_start = vertices_to_mask_fixed(sv)
    fix_end   = vertices_to_mask_fixed(ev)
    fix_swept = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    for iv in interp_vertices:
        fix_swept = np.maximum(fix_swept, vertices_to_mask_fixed(iv))
    fix_delta = np.array([dx / FIXED_WS_RANGE,
                          dy / FIXED_WS_RANGE,
                          dtheta / np.pi], dtype=np.float32)

    return (
        {'start_mask': dyn_start, 'end_mask': dyn_end,
         'swept_mask': dyn_swept, 'delta_pose': dyn_delta, 'distance': dist},
        {'start_mask': fix_start, 'end_mask': fix_end,
         'swept_mask': fix_swept, 'delta_pose': fix_delta, 'distance': dist},
    )


def main():
    np.random.seed(SEED)
    shape_lib = ShapeLibrary()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    dir_dyn = os.path.join(script_dir, 'dataset_ablation2_dynamic')
    dir_fix = os.path.join(script_dir, 'dataset_ablation2_no_scaling')
    os.makedirs(dir_dyn, exist_ok=True)
    os.makedirs(dir_fix, exist_ok=True)

    diffs = list(DIFFICULTY_DIST.keys())
    probs = list(DIFFICULTY_DIST.values())

    print("=" * 60)
    print("Ablation 2: Paired Dataset Generation")
    print("=" * 60)
    print(f"Samples   : {N_SAMPLES}")
    print(f"Seed      : {SEED}")
    print(f"Image size: {IMAGE_SIZE}")
    print(f"Dynamic   : target ratio {TARGET_OBJECT_RATIO}")
    print(f"Fixed     : workspace [{FIXED_WS_MIN}, {FIXED_WS_MAX}]")
    print(f"Output    : {dir_dyn}")
    print(f"            {dir_fix}")
    print("=" * 60)

    for i in tqdm(range(N_SAMPLES), desc="Generating paired samples"):
        difficulty = np.random.choice(diffs, p=probs)
        verts, _, _ = sample_shape(shape_lib, difficulty)
        start_cfg, end_cfg, dist = sample_motion()

        poly = Polygon(0, 0, 0, verts)
        sample_dyn, sample_fix = generate_pair(poly, start_cfg, end_cfg, dist, verts)

        np.savez_compressed(os.path.join(dir_dyn, f'sample_{i:06d}.npz'), **sample_dyn)
        np.savez_compressed(os.path.join(dir_fix, f'sample_{i:06d}.npz'), **sample_fix)

    print(f"\nDone. {N_SAMPLES} paired samples saved.")
    print(f"  Dynamic : {dir_dyn}")
    print(f"  Fixed   : {dir_fix}")


if __name__ == '__main__':
    main()
