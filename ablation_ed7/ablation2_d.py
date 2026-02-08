"""
Ablation 2 - Interactive Testing Tool
======================================
載入 Proposed (Dynamic Scaling) 與 No Scaling (Fixed Coordinate) 兩個模型，
互動式並排比較。

前置：
    python ablation2_GD_no_scale.py
    python ablation2_train.py

Usage:
    python ablation2_d.py
"""

import pygame
import numpy as np
import math
import time
import os
import sys
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass

# Import PyTorch
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
    print("PyTorch available")
except ImportError:
    print("Warning: PyTorch not installed.")
    TORCH_AVAILABLE = False

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    print("Warning: OpenCV not installed.")
    CV2_AVAILABLE = False

# Import model definition
MODEL_AVAILABLE = False
if TORCH_AVAILABLE:
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'edition7'))
        from train_swept_area_net_ed7 import SimpleUNetEd7
        MODEL_AVAILABLE = True
        print("Model definition loaded")
    except ImportError:
        print("Warning: Could not import SimpleUNetEd7")


# ==================== Colors ====================
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
LIGHT_GRAY = (220, 220, 220)
DARK_GRAY = (100, 100, 100)
BLUE = (50, 100, 255)
GREEN = (50, 200, 100)
RED = (255, 50, 50)
YELLOW = (255, 200, 50)
PURPLE = (180, 100, 255)
ORANGE = (255, 150, 50)

# Fixed coordinate workspace (same as ablation2)
FIXED_WS_MIN = -500.0
FIXED_WS_MAX = 1500.0
FIXED_WS_RANGE = FIXED_WS_MAX - FIXED_WS_MIN  # 2000
IMAGE_SIZE = 128
TARGET_OBJECT_RATIO = 0.6


# ==================== Core Classes ====================

@dataclass
class Config:
    x: float
    y: float
    theta: float


class Polygon:
    def __init__(self, x, y, theta, vertices):
        self.x = x; self.y = y; self.theta = theta; self.vertices = vertices

    def get_global_vertices(self):
        c, s = math.cos(self.theta), math.sin(self.theta)
        return [(self.x + vx*c - vy*s, self.y + vx*s + vy*c) for vx, vy in self.vertices]

    def set_config(self, cfg):
        self.x = cfg.x; self.y = cfg.y; self.theta = cfg.theta


# ==================== Dynamic Scaling Helper ====================

class DynamicScalingHelper:
    def __init__(self, image_size=128, target_object_ratio=0.6):
        self.image_size = image_size
        self.target_object_ratio = target_object_ratio
        self.target_size_pixels = int(image_size * target_object_ratio)

    def compute_combined_bbox(self, start_vertices, end_vertices):
        all_v = start_vertices + end_vertices
        xs = [v[0] for v in all_v]; ys = [v[1] for v in all_v]
        return {
            'min_x': min(xs), 'max_x': max(xs),
            'min_y': min(ys), 'max_y': max(ys),
            'width': max(xs) - min(xs), 'height': max(ys) - min(ys),
            'center_x': (min(xs) + max(xs)) / 2,
            'center_y': (min(ys) + max(ys)) / 2,
        }

    def compute_scale_factor(self, combined_bbox):
        actual_size = max(combined_bbox['width'], combined_bbox['height'])
        return self.target_size_pixels / (actual_size + 1e-6)

    def polygon_to_mask(self, vertices, center_x, center_y, scale_factor):
        mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        px_v = []
        for x, y in vertices:
            px = int(self.image_size / 2 + (x - center_x) * scale_factor)
            py = int(self.image_size / 2 - (y - center_y) * scale_factor)
            px_v.append((np.clip(px, 0, self.image_size - 1),
                         np.clip(py, 0, self.image_size - 1)))
        if len(px_v) >= 3:
            cv2.fillPoly(mask, [np.array(px_v, dtype=np.int32)], 1)
        return mask


# ==================== Fixed Coordinate Helper ====================

class FixedCoordHelper:
    def __init__(self, image_size=128, ws_min=-500.0, ws_max=1500.0):
        self.image_size = image_size
        self.ws_min = ws_min
        self.ws_max = ws_max
        self.ws_range = ws_max - ws_min

    def polygon_to_mask(self, vertices):
        mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        px_v = []
        for x, y in vertices:
            px = int((x - self.ws_min) / self.ws_range * (self.image_size - 1))
            py = int((self.image_size - 1) - (y - self.ws_min) / self.ws_range * (self.image_size - 1))
            px_v.append((np.clip(px, 0, self.image_size - 1),
                         np.clip(py, 0, self.image_size - 1)))
        if len(px_v) >= 3:
            cv2.fillPoly(mask, [np.array(px_v, dtype=np.int32)], 1)
        return mask


# ==================== Ground Truth ====================

def generate_gt_dynamic(shape_vertices, start_cfg, end_cfg, scaling_helper, steps=150):
    poly = Polygon(0, 0, 0, shape_vertices)
    poly.set_config(start_cfg); sv = poly.get_global_vertices()
    poly.set_config(end_cfg);   ev = poly.get_global_vertices()

    bbox = scaling_helper.compute_combined_bbox(sv, ev)
    sf = scaling_helper.compute_scale_factor(bbox)
    cx, cy = bbox['center_x'], bbox['center_y']

    start_mask = scaling_helper.polygon_to_mask(sv, cx, cy, sf)
    end_mask   = scaling_helper.polygon_to_mask(ev, cx, cy, sf)

    swept = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    for i in range(steps + 1):
        t = i / steps
        c = Config(start_cfg.x + t*(end_cfg.x - start_cfg.x),
                   start_cfg.y + t*(end_cfg.y - start_cfg.y),
                   start_cfg.theta + t*(end_cfg.theta - start_cfg.theta))
        poly.set_config(c)
        swept = np.maximum(swept, scaling_helper.polygon_to_mask(
            poly.get_global_vertices(), cx, cy, sf))

    return {'start_mask': start_mask, 'end_mask': end_mask, 'swept_mask': swept,
            'bbox': bbox, 'scale_factor': sf}


def generate_gt_fixed(shape_vertices, start_cfg, end_cfg, fixed_helper, steps=150):
    poly = Polygon(0, 0, 0, shape_vertices)
    poly.set_config(start_cfg); start_mask = fixed_helper.polygon_to_mask(poly.get_global_vertices())
    poly.set_config(end_cfg);   end_mask   = fixed_helper.polygon_to_mask(poly.get_global_vertices())

    swept = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    for i in range(steps + 1):
        t = i / steps
        c = Config(start_cfg.x + t*(end_cfg.x - start_cfg.x),
                   start_cfg.y + t*(end_cfg.y - start_cfg.y),
                   start_cfg.theta + t*(end_cfg.theta - start_cfg.theta))
        poly.set_config(c)
        swept = np.maximum(swept, fixed_helper.polygon_to_mask(poly.get_global_vertices()))

    return {'start_mask': start_mask, 'end_mask': end_mask, 'swept_mask': swept}


# ==================== Model Predictors ====================

class ProposedPredictor:
    """Proposed model with Dynamic Scaling"""
    def __init__(self, model_path, device='cpu'):
        self.device = device
        self.model = None
        self.model_loaded = False
        self.scaling_helper = DynamicScalingHelper()

        if not MODEL_AVAILABLE or not os.path.exists(model_path):
            print(f"Proposed model not found: {model_path}")
            return

        self.model = SimpleUNetEd7(in_channels=2).to(device)
        ckpt = torch.load(model_path, map_location=device, weights_only=False)
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.model.eval()
        self.model_loaded = True
        print(f"Proposed model loaded (Val IoU: {ckpt.get('val_iou', 'N/A'):.4f})")

        # Warmup
        with torch.no_grad():
            self.model(torch.randn(1, 2, 128, 128).to(device),
                       torch.randn(1, 3).to(device))

    def predict(self, shape_vertices, start_cfg, end_cfg):
        if not self.model_loaded:
            return None, {}

        poly = Polygon(0, 0, 0, shape_vertices)
        poly.set_config(start_cfg); sv = poly.get_global_vertices()
        poly.set_config(end_cfg);   ev = poly.get_global_vertices()

        bbox = self.scaling_helper.compute_combined_bbox(sv, ev)
        sf = self.scaling_helper.compute_scale_factor(bbox)
        cx, cy = bbox['center_x'], bbox['center_y']

        start_mask = self.scaling_helper.polygon_to_mask(sv, cx, cy, sf)
        end_mask   = self.scaling_helper.polygon_to_mask(ev, cx, cy, sf)

        inp = torch.stack([torch.FloatTensor(start_mask),
                           torch.FloatTensor(end_mask)]).unsqueeze(0).to(self.device)

        dx = end_cfg.x - start_cfg.x
        dy = end_cfg.y - start_cfg.y
        dth = np.arctan2(np.sin(end_cfg.theta - start_cfg.theta),
                         np.cos(end_cfg.theta - start_cfg.theta))
        bbox_size = max(bbox['width'], bbox['height'])
        motion = torch.FloatTensor([dx/(bbox_size+1e-6), dy/(bbox_size+1e-6),
                                    dth/np.pi]).unsqueeze(0).to(self.device)

        with torch.no_grad():
            pred = self.model(inp, motion).squeeze().cpu().numpy()

        return pred, {'bbox_size': bbox_size, 'scale_factor': sf,
                      'dx': dx, 'dy': dy, 'dth_deg': np.degrees(dth)}


class NoScalePredictor:
    """No Scaling model with Fixed Coordinate"""
    def __init__(self, model_path, device='cpu'):
        self.device = device
        self.model = None
        self.model_loaded = False
        self.fixed_helper = FixedCoordHelper()

        if not MODEL_AVAILABLE or not os.path.exists(model_path):
            print(f"No Scaling model not found: {model_path}")
            return

        self.model = SimpleUNetEd7(in_channels=2).to(device)
        ckpt = torch.load(model_path, map_location=device, weights_only=False)
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.model.eval()
        self.model_loaded = True
        print(f"No Scaling model loaded (Val IoU: {ckpt.get('val_iou', 'N/A'):.4f})")

        with torch.no_grad():
            self.model(torch.randn(1, 2, 128, 128).to(device),
                       torch.randn(1, 3).to(device))

    def predict(self, shape_vertices, start_cfg, end_cfg):
        if not self.model_loaded:
            return None, {}

        poly = Polygon(0, 0, 0, shape_vertices)
        poly.set_config(start_cfg); start_mask = self.fixed_helper.polygon_to_mask(poly.get_global_vertices())
        poly.set_config(end_cfg);   end_mask   = self.fixed_helper.polygon_to_mask(poly.get_global_vertices())

        inp = torch.stack([torch.FloatTensor(start_mask),
                           torch.FloatTensor(end_mask)]).unsqueeze(0).to(self.device)

        dx = end_cfg.x - start_cfg.x
        dy = end_cfg.y - start_cfg.y
        dth = np.arctan2(np.sin(end_cfg.theta - start_cfg.theta),
                         np.cos(end_cfg.theta - start_cfg.theta))
        motion = torch.FloatTensor([dx/FIXED_WS_RANGE, dy/FIXED_WS_RANGE,
                                    dth/np.pi]).unsqueeze(0).to(self.device)

        with torch.no_grad():
            pred = self.model(inp, motion).squeeze().cpu().numpy()

        return pred, {'dx': dx, 'dy': dy, 'dth_deg': np.degrees(dth)}


# ==================== Metrics ====================

def compute_metrics(gt_mask, pred):
    pred_bin = (pred > 0.5).astype(np.float32)
    gt_f = gt_mask.astype(np.float32)
    tp = (pred_bin * gt_f).sum()
    fp = (pred_bin * (1 - gt_f)).sum()
    fn = ((1 - pred_bin) * gt_f).sum()
    union = pred_bin.sum() + gt_f.sum() - tp
    iou = tp / (union + 1e-6)
    prec = tp / (tp + fp + 1e-6)
    rec = tp / (tp + fn + 1e-6)
    f1 = 2 * prec * rec / (prec + rec + 1e-6)
    return {'iou': float(iou), 'precision': float(prec),
            'recall': float(rec), 'f1': float(f1)}


# ==================== Interactive Tester ====================

class InteractiveAblation2Tester:
    def __init__(self, proposed_path, noscale_path):
        pygame.init()

        self.width = 1600
        self.height = 950
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("Ablation 2: Proposed (Dynamic Scaling) vs No Scaling (Fixed Coordinate)")

        self.font_title = pygame.font.Font(None, 28)
        self.font_large = pygame.font.Font(None, 24)
        self.font_medium = pygame.font.Font(None, 20)
        self.font_small = pygame.font.Font(None, 17)

        # World coordinate range (matches fixed workspace [-500, 1500])
        self.world_min = -500.0
        self.world_max = 1500.0
        self.world_range = self.world_max - self.world_min  # 2000

        # Layout
        self.workspace_rect = pygame.Rect(10, 10, 600, 600)
        self.result_rect = pygame.Rect(620, 10, 970, 780)
        self.control_rect = pygame.Rect(10, 800, 1580, 140)

        # Helpers
        self.scaling_helper = DynamicScalingHelper()
        self.fixed_helper = FixedCoordHelper()

        # Models
        self.proposed = ProposedPredictor(proposed_path)
        self.noscale = NoScalePredictor(noscale_path)

        # State
        self.mode = 'DRAW'
        self.shape_vertices = []
        self.shape_center = None
        self.start_config = None
        self.end_config = None

        # Results
        self.gt_dyn = None
        self.gt_fix = None
        self.pred_proposed = None
        self.pred_noscale = None
        self.metrics_proposed = None
        self.metrics_noscale = None

        # Drawing state
        self.temp_vertices = []
        self.rotating_start = False
        self.rotating_end = False

        print("Ablation 2 Interactive Tester initialized!")

    def world_to_screen(self, x, y):
        sx = int(self.workspace_rect.x + (x - self.world_min) / self.world_range * self.workspace_rect.width)
        sy = int(self.workspace_rect.y + self.workspace_rect.height
                 - (y - self.world_min) / self.world_range * self.workspace_rect.height)
        return sx, sy

    def screen_to_world(self, sx, sy):
        x = (sx - self.workspace_rect.x) / self.workspace_rect.width * self.world_range + self.world_min
        y = (self.workspace_rect.height - (sy - self.workspace_rect.y)) / self.workspace_rect.height * self.world_range + self.world_min
        return x, y

    def draw_workspace(self):
        pygame.draw.rect(self.screen, WHITE, self.workspace_rect)
        pygame.draw.rect(self.screen, DARK_GRAY, self.workspace_rect, 3)

        title = self.font_medium.render(f"Workspace ({int(self.world_min)} ~ {int(self.world_max)})", True, DARK_GRAY)
        self.screen.blit(title, (self.workspace_rect.x + 5, self.workspace_rect.y + 5))

        grid_size = 200
        i = int(self.world_min)
        while i <= int(self.world_max):
            sx, sy = self.world_to_screen(i, self.world_min)
            ex, ey = self.world_to_screen(i, self.world_max)
            color = DARK_GRAY if i == 0 else LIGHT_GRAY
            pygame.draw.line(self.screen, color, (sx, sy), (ex, ey), 1)
            sx, sy = self.world_to_screen(self.world_min, i)
            ex, ey = self.world_to_screen(self.world_max, i)
            pygame.draw.line(self.screen, color, (sx, sy), (ex, ey), 1)
            i += grid_size

    def draw_shape_at_config(self, config, color, label="", alpha=255):
        if not self.shape_vertices or len(self.shape_vertices) < 3:
            return

        cos_t = math.cos(config.theta)
        sin_t = math.sin(config.theta)
        global_v = [(config.x + vx*cos_t - vy*sin_t,
                     config.y + vx*sin_t + vy*cos_t) for vx, vy in self.shape_vertices]
        screen_v = [self.world_to_screen(x, y) for x, y in global_v]

        if alpha < 255:
            surface = pygame.Surface((self.workspace_rect.width, self.workspace_rect.height), pygame.SRCALPHA)
            pygame.draw.polygon(surface, (*color, alpha),
                                [(x - self.workspace_rect.x, y - self.workspace_rect.y) for x, y in screen_v])
            self.screen.blit(surface, (self.workspace_rect.x, self.workspace_rect.y))
        else:
            pygame.draw.polygon(self.screen, color, screen_v)

        pygame.draw.polygon(self.screen, BLACK, screen_v, 2)

        cx, cy = self.world_to_screen(config.x, config.y)
        pygame.draw.circle(self.screen, BLACK, (cx, cy), 4)
        arrow_len = 30
        ax = cx + arrow_len * cos_t
        ay = cy + arrow_len * sin_t
        pygame.draw.line(self.screen, BLACK, (cx, cy), (int(ax), int(ay)), 2)

        if label:
            text = self.font_small.render(label, True, BLACK)
            bg = text.get_rect(); bg.x = cx + 15; bg.y = cy - 20; bg.inflate_ip(6, 2)
            pygame.draw.rect(self.screen, WHITE, bg)
            pygame.draw.rect(self.screen, BLACK, bg, 1)
            self.screen.blit(text, (cx + 18, cy - 19))

    def draw_temp_shape(self):
        if len(self.temp_vertices) < 1:
            return
        for i, (x, y) in enumerate(self.temp_vertices):
            sx, sy = self.world_to_screen(x, y)
            pygame.draw.circle(self.screen, BLUE, (sx, sy), 5)
            text = self.font_small.render(str(i), True, BLACK)
            self.screen.blit(text, (sx + 8, sy - 8))
        if len(self.temp_vertices) >= 2:
            sv = [self.world_to_screen(x, y) for x, y in self.temp_vertices]
            pygame.draw.lines(self.screen, BLUE, False, sv, 2)
            s0 = self.world_to_screen(self.temp_vertices[0][0], self.temp_vertices[0][1])
            s1 = self.world_to_screen(self.temp_vertices[-1][0], self.temp_vertices[-1][1])
            pygame.draw.line(self.screen, LIGHT_GRAY, s1, s0, 1)

    def _draw_mask(self, mask, x, y, size, label, heatmap=False):
        text = self.font_small.render(label, True, BLACK)
        self.screen.blit(text, (x, y - 15))

        if heatmap:
            colored = (mask * 255).astype(np.uint8)
            if CV2_AVAILABLE:
                colored = cv2.applyColorMap(colored, cv2.COLORMAP_HOT)
                colored = cv2.resize(colored, (size, size), interpolation=cv2.INTER_NEAREST)
            else:
                colored = np.stack([colored]*3, axis=-1)
        else:
            colored = np.stack([mask * 255] * 3, axis=-1).astype(np.uint8)
            if CV2_AVAILABLE:
                colored = cv2.resize(colored, (size, size), interpolation=cv2.INTER_NEAREST)

        surf = pygame.surfarray.make_surface(np.transpose(colored, (1, 0, 2)))
        self.screen.blit(surf, (x, y))
        pygame.draw.rect(self.screen, DARK_GRAY, (x, y, size, size), 1)

    def _draw_diff(self, gt, pred, x, y, size, label):
        text = self.font_small.render(label, True, BLACK)
        self.screen.blit(text, (x, y - 15))

        pred_bin = (pred > 0.5).astype(np.uint8) if pred is not None else np.zeros_like(gt)
        diff = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
        tp = gt * pred_bin
        diff[..., 0] += tp * 255; diff[..., 1] += tp * 255; diff[..., 2] += tp * 255
        fp = pred_bin * (1 - gt)
        diff[..., 0] += fp * 255; diff[..., 1] += fp * 255
        fn = gt * (1 - pred_bin)
        diff[..., 2] += fn * 255

        if CV2_AVAILABLE:
            diff = cv2.resize(diff, (size, size), interpolation=cv2.INTER_NEAREST)

        surf = pygame.surfarray.make_surface(np.transpose(diff, (1, 0, 2)))
        self.screen.blit(surf, (x, y))
        pygame.draw.rect(self.screen, DARK_GRAY, (x, y, size, size), 1)

    def draw_results(self):
        pygame.draw.rect(self.screen, WHITE, self.result_rect)
        pygame.draw.rect(self.screen, DARK_GRAY, self.result_rect, 3)

        if self.gt_dyn is None:
            text = self.font_medium.render("Run test to see results (R)", True, DARK_GRAY)
            self.screen.blit(text, (self.result_rect.x + 300, self.result_rect.y + 350))
            return

        rx = self.result_rect.x
        ry = self.result_rect.y
        cell = 150
        gap = 8

        # ---- Row 1: Proposed (Dynamic Scaling) ----
        header_y = ry + 5
        text = self.font_title.render("Proposed (Dynamic Scaling)", True, BLUE)
        self.screen.blit(text, (rx + 10, header_y))

        row1_y = header_y + 30
        self._draw_mask(self.gt_dyn['start_mask'], rx + gap, row1_y, cell, "Start")
        self._draw_mask(self.gt_dyn['end_mask'], rx + gap + (cell + gap), row1_y, cell, "End")
        self._draw_mask(self.gt_dyn['swept_mask'], rx + gap + 2*(cell + gap), row1_y, cell, "GT Swept")

        if self.pred_proposed is not None:
            self._draw_mask(self.pred_proposed, rx + gap + 3*(cell + gap), row1_y, cell, "NN Predict", heatmap=True)
            pred_bin = (self.pred_proposed > 0.5).astype(np.uint8)
            self._draw_mask(pred_bin, rx + gap + 4*(cell + gap), row1_y, cell, "NN Binary")
            self._draw_diff(self.gt_dyn['swept_mask'], self.pred_proposed,
                            rx + gap + 5*(cell + gap), row1_y, cell, "Diff")

        # Metrics for Proposed
        if self.metrics_proposed:
            my = row1_y + cell + 5
            m = self.metrics_proposed
            line = f"IoU: {m['iou']:.4f}  Prec: {m['precision']:.4f}  Rec: {m['recall']:.4f}  F1: {m['f1']:.4f}"
            text = self.font_small.render(line, True, BLUE)
            self.screen.blit(text, (rx + gap, my))

        # ---- Row 2: No Scaling (Fixed Coordinate) ----
        row2_header_y = row1_y + cell + 30
        text = self.font_title.render("No Scaling (Fixed Coordinate)", True, RED)
        self.screen.blit(text, (rx + 10, row2_header_y))

        row2_y = row2_header_y + 30
        self._draw_mask(self.gt_fix['start_mask'], rx + gap, row2_y, cell, "Start")
        self._draw_mask(self.gt_fix['end_mask'], rx + gap + (cell + gap), row2_y, cell, "End")
        self._draw_mask(self.gt_fix['swept_mask'], rx + gap + 2*(cell + gap), row2_y, cell, "GT Swept")

        if self.pred_noscale is not None:
            self._draw_mask(self.pred_noscale, rx + gap + 3*(cell + gap), row2_y, cell, "NN Predict", heatmap=True)
            pred_bin = (self.pred_noscale > 0.5).astype(np.uint8)
            self._draw_mask(pred_bin, rx + gap + 4*(cell + gap), row2_y, cell, "NN Binary")
            self._draw_diff(self.gt_fix['swept_mask'], self.pred_noscale,
                            rx + gap + 5*(cell + gap), row2_y, cell, "Diff")

        # Metrics for No Scaling
        if self.metrics_noscale:
            my = row2_y + cell + 5
            m = self.metrics_noscale
            line = f"IoU: {m['iou']:.4f}  Prec: {m['precision']:.4f}  Rec: {m['recall']:.4f}  F1: {m['f1']:.4f}"
            text = self.font_small.render(line, True, RED)
            self.screen.blit(text, (rx + gap, my))

        # ---- Comparison Summary ----
        if self.metrics_proposed and self.metrics_noscale:
            cmp_y = row2_y + cell + 30
            pygame.draw.line(self.screen, DARK_GRAY, (rx + 10, cmp_y), (rx + 960, cmp_y), 1)
            cmp_y += 10

            text = self.font_title.render("Comparison", True, BLACK)
            self.screen.blit(text, (rx + 10, cmp_y))
            cmp_y += 28

            iou_p = self.metrics_proposed['iou']
            iou_n = self.metrics_noscale['iou']
            gap_val = iou_p - iou_n

            lines = [
                f"Proposed IoU: {iou_p:.4f}     No Scaling IoU: {iou_n:.4f}     Gap: {gap_val:+.4f}",
            ]
            if gap_val > 0:
                lines.append("=> Proposed (Dynamic Scaling) is better")
            elif gap_val < 0:
                lines.append("=> No Scaling (Fixed Coordinate) is better")
            else:
                lines.append("=> Both methods are equal")

            for line in lines:
                color = GREEN if gap_val > 0 else (RED if gap_val < 0 else BLACK)
                text = self.font_medium.render(line, True, color)
                self.screen.blit(text, (rx + 10, cmp_y))
                cmp_y += 22

            # Diff legend
            cmp_y += 5
            legend = "Diff: White=TP  Yellow=FP  Blue=FN"
            text = self.font_small.render(legend, True, DARK_GRAY)
            self.screen.blit(text, (rx + 10, cmp_y))

    def draw_controls(self):
        pygame.draw.rect(self.screen, WHITE, self.control_rect)
        pygame.draw.rect(self.screen, DARK_GRAY, self.control_rect, 3)

        mode_colors = {'DRAW': BLUE, 'SET_START': GREEN, 'SET_END': ORANGE}
        text = self.font_large.render(f"Mode: {self.mode}", True, mode_colors.get(self.mode, BLACK))
        self.screen.blit(text, (self.control_rect.x + 20, self.control_rect.y + 10))

        instructions = {
            'DRAW': "Click to add vertices | ENTER to finish | ESC to clear",
            'SET_START': "Click to set START | Drag to rotate | ENTER when done",
            'SET_END': "Click to set END | Drag to rotate | ENTER when done",
        }
        text = self.font_small.render(instructions.get(self.mode, ""), True, DARK_GRAY)
        self.screen.blit(text, (self.control_rect.x + 20, self.control_rect.y + 40))

        shortcuts = "R: Run Test | C: Clear All | Q: Quit"
        text = self.font_small.render(shortcuts, True, BLACK)
        self.screen.blit(text, (self.control_rect.x + 20, self.control_rect.y + 65))

        info = "Ablation 2: Proposed (Dynamic Scaling) vs No Scaling (Fixed Coordinate [-500, 1500])"
        text = self.font_small.render(info, True, PURPLE)
        self.screen.blit(text, (self.control_rect.x + 20, self.control_rect.y + 90))

        # Model status
        status_p = "Loaded" if self.proposed.model_loaded else "NOT loaded"
        status_n = "Loaded" if self.noscale.model_loaded else "NOT loaded"
        status = f"Proposed: {status_p} | No Scaling: {status_n}"
        text = self.font_small.render(status, True, DARK_GRAY)
        self.screen.blit(text, (self.control_rect.x + 20, self.control_rect.y + 112))

    def run_test(self):
        if not self.shape_vertices or not self.start_config or not self.end_config:
            print("Need shape, start config, and end config!")
            return

        print("\n" + "="*60)
        print("Running Ablation 2 Test")
        print("="*60)
        print(f"Start pose: x={self.start_config.x:.1f}, y={self.start_config.y:.1f}, "
              f"theta={np.degrees(self.start_config.theta):.1f} deg")
        print(f"End   pose: x={self.end_config.x:.1f}, y={self.end_config.y:.1f}, "
              f"theta={np.degrees(self.end_config.theta):.1f} deg")

        # GT Dynamic Scaling
        t0 = time.time()
        self.gt_dyn = generate_gt_dynamic(self.shape_vertices, self.start_config,
                                           self.end_config, self.scaling_helper)
        t_gt_dyn = (time.time() - t0) * 1000

        # GT Fixed Coordinate
        t0 = time.time()
        self.gt_fix = generate_gt_fixed(self.shape_vertices, self.start_config,
                                         self.end_config, self.fixed_helper)
        t_gt_fix = (time.time() - t0) * 1000

        # Proposed prediction
        if self.proposed.model_loaded:
            t0 = time.time()
            self.pred_proposed, info_p = self.proposed.predict(
                self.shape_vertices, self.start_config, self.end_config)
            t_nn_p = (time.time() - t0) * 1000
            self.metrics_proposed = compute_metrics(self.gt_dyn['swept_mask'], self.pred_proposed)
            print(f"\nProposed (Dynamic Scaling):")
            print(f"  IoU: {self.metrics_proposed['iou']:.4f}  "
                  f"Prec: {self.metrics_proposed['precision']:.4f}  "
                  f"Rec: {self.metrics_proposed['recall']:.4f}  "
                  f"F1: {self.metrics_proposed['f1']:.4f}")
            print(f"  GT: {t_gt_dyn:.1f}ms  NN: {t_nn_p:.1f}ms")

        # No Scaling prediction
        if self.noscale.model_loaded:
            t0 = time.time()
            self.pred_noscale, info_n = self.noscale.predict(
                self.shape_vertices, self.start_config, self.end_config)
            t_nn_n = (time.time() - t0) * 1000
            self.metrics_noscale = compute_metrics(self.gt_fix['swept_mask'], self.pred_noscale)
            print(f"\nNo Scaling (Fixed Coordinate):")
            print(f"  IoU: {self.metrics_noscale['iou']:.4f}  "
                  f"Prec: {self.metrics_noscale['precision']:.4f}  "
                  f"Rec: {self.metrics_noscale['recall']:.4f}  "
                  f"F1: {self.metrics_noscale['f1']:.4f}")
            print(f"  GT: {t_gt_fix:.1f}ms  NN: {t_nn_n:.1f}ms")

        if self.metrics_proposed and self.metrics_noscale:
            gap = self.metrics_proposed['iou'] - self.metrics_noscale['iou']
            print(f"\nIoU Gap: {gap:+.4f}")

    def handle_events(self):
        mouse_pos = pygame.mouse.get_pos()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q:
                    return False
                elif event.key == pygame.K_c:
                    self.shape_vertices = []; self.temp_vertices = []
                    self.start_config = None; self.end_config = None
                    self.gt_dyn = None; self.gt_fix = None
                    self.pred_proposed = None; self.pred_noscale = None
                    self.metrics_proposed = None; self.metrics_noscale = None
                    self.mode = 'DRAW'
                    print("Cleared all")
                elif event.key == pygame.K_r:
                    self.run_test()
                elif event.key == pygame.K_RETURN:
                    if self.mode == 'DRAW' and len(self.temp_vertices) >= 3:
                        cx = sum(v[0] for v in self.temp_vertices) / len(self.temp_vertices)
                        cy = sum(v[1] for v in self.temp_vertices) / len(self.temp_vertices)
                        self.shape_vertices = [(v[0]-cx, v[1]-cy) for v in self.temp_vertices]
                        self.shape_center = (cx, cy)
                        self.temp_vertices = []
                        self.mode = 'SET_START'
                        print(f"Shape: {len(self.shape_vertices)} vertices, center ({cx:.1f}, {cy:.1f})")
                    elif self.mode == 'SET_START' and self.start_config:
                        self.mode = 'SET_END'
                        self.rotating_start = False
                        print(f"Start: ({self.start_config.x:.1f}, {self.start_config.y:.1f}, "
                              f"{np.degrees(self.start_config.theta):.1f} deg)")
                    elif self.mode == 'SET_END' and self.end_config:
                        self.rotating_end = False
                        print(f"End: ({self.end_config.x:.1f}, {self.end_config.y:.1f}, "
                              f"{np.degrees(self.end_config.theta):.1f} deg)")
                        print("Press R to run test")
                elif event.key == pygame.K_ESCAPE:
                    if self.mode == 'DRAW':
                        self.temp_vertices = []

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                wx, wy = self.screen_to_world(mouse_pos[0], mouse_pos[1])
                if self.mode == 'DRAW':
                    self.temp_vertices.append((wx, wy))
                elif self.mode == 'SET_START':
                    self.start_config = Config(wx, wy, 0)
                    self.rotating_start = True
                elif self.mode == 'SET_END':
                    self.end_config = Config(wx, wy, 0)
                    self.rotating_end = True

            if event.type == pygame.MOUSEMOTION:
                wx, wy = self.screen_to_world(mouse_pos[0], mouse_pos[1])
                if self.rotating_start and self.start_config:
                    self.start_config.theta = math.atan2(wy - self.start_config.y,
                                                          wx - self.start_config.x)
                elif self.rotating_end and self.end_config:
                    self.end_config.theta = math.atan2(wy - self.end_config.y,
                                                        wx - self.end_config.x)
        return True

    def run(self):
        clock = pygame.time.Clock()
        running = True
        while running:
            running = self.handle_events()
            self.screen.fill(BLACK)
            self.draw_workspace()
            self.draw_results()
            self.draw_controls()

            if self.mode == 'DRAW':
                self.draw_temp_shape()
            else:
                if self.start_config:
                    self.draw_shape_at_config(self.start_config, BLUE, "START", alpha=150)
                if self.end_config:
                    self.draw_shape_at_config(self.end_config, GREEN, "END", alpha=150)

            pygame.display.flip()
            clock.tick(60)
        pygame.quit()


# ==================== Main ====================

def main():
    print("\n" + "="*60)
    print("Ablation 2: Interactive Comparison Tool")
    print("Proposed (Dynamic Scaling) vs No Scaling (Fixed Coordinate)")
    print("="*60 + "\n")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(script_dir, 'ablation2_model')

    proposed_path = os.path.join(model_dir, 'best_proposed_(with_scaling).pth')
    noscale_path  = os.path.join(model_dir, 'best_no_scaling.pth')

    for p, label in [(proposed_path, 'Proposed'), (noscale_path, 'No Scaling')]:
        if not os.path.exists(p):
            print(f"Warning: {label} model not found: {p}")
            print("  Please run: python ablation2_train.py\n")

    tester = InteractiveAblation2Tester(proposed_path, noscale_path)
    tester.run()


if __name__ == '__main__':
    main()
