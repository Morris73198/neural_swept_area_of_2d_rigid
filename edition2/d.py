"""
Interactive Swept Area Testing Tool - Optimized UI
優化版本：改進視覺布局和可讀性
"""

import pygame
import numpy as np
import math
import time
import os
import sys
from typing import List, Tuple, Optional
from dataclasses import dataclass

# 嘗試導入 PyTorch
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
    print("✓ PyTorch available")
except ImportError:
    print("⚠️  Warning: PyTorch not installed. Running in GT-only mode.")
    TORCH_AVAILABLE = False

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    print("⚠️  Warning: OpenCV not installed. Some features may be limited.")
    CV2_AVAILABLE = False

# 嘗試導入模型定義
MODEL_AVAILABLE = False
if TORCH_AVAILABLE:
    try:
        from train_swept_area_net import SweptAreaNet
        MODEL_AVAILABLE = True
        print("✓ Model definition loaded from train_swept_area_net.py")
    except ImportError:
        print("⚠️  Warning: Could not import SweptAreaNet from train_swept_area_net.py")


# ==================== 核心類別 ====================

@dataclass
class Config:
    """配置類別 (x, y, theta)"""
    x: float
    y: float
    theta: float


class Triangle:
    """三角形類別"""
    def __init__(self, v0: Tuple[float, float], v1: Tuple[float, float], v2: Tuple[float, float]):
        self.vertices = [v0, v1, v2]


class Polygon:
    """多邊形類別"""
    def __init__(self, x: float, y: float, theta: float, vertices: List[Tuple[float, float]]):
        self.x = x
        self.y = y
        self.theta = theta
        self.vertices = vertices
        self.triangles = self._triangulate()
    
    def _triangulate(self) -> List[Triangle]:
        if len(self.vertices) < 3:
            return []
        if len(self.vertices) == 3:
            return [Triangle(self.vertices[0], self.vertices[1], self.vertices[2])]
        
        triangles = []
        vertices = self.vertices.copy()
        
        while len(vertices) > 3:
            ear_found = False
            for i in range(len(vertices)):
                v_prev = vertices[(i - 1) % len(vertices)]
                v_curr = vertices[i]
                v_next = vertices[(i + 1) % len(vertices)]
                
                if self._is_ear(vertices, i):
                    triangles.append(Triangle(v_prev, v_curr, v_next))
                    vertices.pop(i)
                    ear_found = True
                    break
            
            if not ear_found:
                for i in range(1, len(vertices) - 1):
                    triangles.append(Triangle(vertices[0], vertices[i], vertices[i + 1]))
                break
        
        if len(vertices) == 3:
            triangles.append(Triangle(vertices[0], vertices[1], vertices[2]))
        
        return triangles
    
    def _is_ear(self, vertices: List[Tuple[float, float]], index: int) -> bool:
        n = len(vertices)
        v_prev = vertices[(index - 1) % n]
        v_curr = vertices[index]
        v_next = vertices[(index + 1) % n]
        
        cross = (v_curr[0] - v_prev[0]) * (v_next[1] - v_prev[1]) - \
                (v_curr[1] - v_prev[1]) * (v_next[0] - v_prev[0])
        
        if cross <= 0:
            return False
        
        for i, v in enumerate(vertices):
            if i in [(index - 1) % n, index, (index + 1) % n]:
                continue
            if self._point_in_triangle(v, v_prev, v_curr, v_next):
                return False
        
        return True
    
    def _point_in_triangle(self, p: Tuple[float, float], 
                          a: Tuple[float, float], 
                          b: Tuple[float, float], 
                          c: Tuple[float, float]) -> bool:
        def sign(p1, p2, p3):
            return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
        
        d1 = sign(p, a, b)
        d2 = sign(p, b, c)
        d3 = sign(p, c, a)
        
        has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
        has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
        
        return not (has_neg and has_pos)
    
    def get_global_vertices(self) -> List[Tuple[float, float]]:
        global_vertices = []
        cos_theta = math.cos(self.theta)
        sin_theta = math.sin(self.theta)
        
        for vx, vy in self.vertices:
            global_x = self.x + vx * cos_theta - vy * sin_theta
            global_y = self.y + vx * sin_theta + vy * cos_theta
            global_vertices.append((global_x, global_y))
        
        return global_vertices
    
    def set_config(self, config: Config):
        self.x = config.x
        self.y = config.y
        self.theta = config.theta


class GroundTruthGenerator:
    """Ground Truth 生成器"""
    
    def __init__(self, 
                 image_size: int = 128,
                 workspace_min: float = 0.0,
                 workspace_max: float = 700.0):
        self.image_size = image_size
        self.workspace_min = workspace_min
        self.workspace_max = workspace_max
        self.workspace_range = workspace_max - workspace_min
    
    def world_to_pixel(self, x: float, y: float) -> Tuple[int, int]:
        px = int((x - self.workspace_min) / self.workspace_range * (self.image_size - 1))
        py = int((y - self.workspace_min) / self.workspace_range * (self.image_size - 1))
        px = np.clip(px, 0, self.image_size - 1)
        py = np.clip(py, 0, self.image_size - 1)
        return px, py
    
    def polygon_to_mask(self, vertices: List[Tuple[float, float]]) -> np.ndarray:
        mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        pixel_vertices = [self.world_to_pixel(x, y) for x, y in vertices]
        
        if len(pixel_vertices) < 3:
            return mask
        
        mask = self._fill_polygon(mask, pixel_vertices)
        return mask
    
    def _fill_polygon(self, mask: np.ndarray, vertices: List[Tuple[int, int]]) -> np.ndarray:
        if len(vertices) < 3:
            return mask
        
        ys = [v[1] for v in vertices]
        min_y = max(0, min(ys))
        max_y = min(self.image_size - 1, max(ys))
        
        for y in range(min_y, max_y + 1):
            intersections = []
            n = len(vertices)
            
            for i in range(n):
                x1, y1 = vertices[i]
                x2, y2 = vertices[(i + 1) % n]
                
                if (y1 <= y < y2) or (y2 <= y < y1):
                    if y2 != y1:
                        x = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                        intersections.append(int(x))
            
            intersections.sort()
            
            for i in range(0, len(intersections) - 1, 2):
                x_start = max(0, intersections[i])
                x_end = min(self.image_size - 1, intersections[i + 1])
                mask[y, x_start:x_end + 1] = 1
        
        return mask
    
    def interpolate_path(self, config0: Config, config1: Config, steps: int) -> List[Config]:
        path = []
        for i in range(steps + 1):
            t = i / steps
            config = Config(
                x=config0.x + t * (config1.x - config0.x),
                y=config0.y + t * (config1.y - config0.y),
                theta=config0.theta + t * (config1.theta - config0.theta)
            )
            path.append(config)
        return path
    
    def generate_ground_truth(self, 
                             shape_vertices: List[Tuple[float, float]],
                             start_config: Config,
                             end_config: Config,
                             interpolation_steps: int = 150):
        
        polygon = Polygon(0, 0, 0, shape_vertices)
        
        swept_mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        path = self.interpolate_path(start_config, end_config, interpolation_steps)
        
        for config in path:
            polygon.set_config(config)
            vertices = polygon.get_global_vertices()
            polygon_mask = self.polygon_to_mask(vertices)
            swept_mask = np.maximum(swept_mask, polygon_mask)
        
        polygon.set_config(start_config)
        start_vertices = polygon.get_global_vertices()
        start_mask = self.polygon_to_mask(start_vertices)
        
        polygon.set_config(end_config)
        end_vertices = polygon.get_global_vertices()
        end_mask = self.polygon_to_mask(end_vertices)
        
        return {
            'start_mask': start_mask,
            'end_mask': end_mask,
            'swept_mask': swept_mask
        }


class ModelTester:
    """模型測試器"""
    
    def __init__(self, model_path: str, device: str = 'cpu', workspace_max: float = 700.0):
        self.device = device
        self.workspace_max = workspace_max  # ⭐ 新增
        self.model = None
        self.model_loaded = False
        
        if not MODEL_AVAILABLE:
            print("⚠️  Model definition not available")
            return
        
        if not os.path.exists(model_path):
            print(f"⚠️  Model file not found: {model_path}")
            return
        
        try:
            print(f"Loading model from {model_path}...")
            self.model = SweptAreaNet(in_channels=2).to(device)
            checkpoint = torch.load(model_path, map_location=device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            self.model_loaded = True
            
            print(f"✓ Model loaded successfully!")
            val_iou = checkpoint.get('val_iou', 'N/A')
            if val_iou != 'N/A':
                print(f"  Validation IoU: {val_iou:.4f}")
        except Exception as e:
            print(f"⚠️  Error loading model: {e}")
    
    def predict(self, start_mask: np.ndarray, end_mask: np.ndarray, 
                start_config: Config, end_config: Config) -> np.ndarray:
        
        if not self.model_loaded:
            return np.zeros_like(start_mask, dtype=np.float32)
        
        inputs = torch.stack([
            torch.FloatTensor(start_mask),
            torch.FloatTensor(end_mask)
        ]).unsqueeze(0).to(self.device)
        
        delta_x = end_config.x - start_config.x
        delta_y = end_config.y - start_config.y
        delta_theta = end_config.theta - start_config.theta

        # ⭐ 新版正規化：使用 workspace_max（通用化）
        delta_x /= self.workspace_max
        delta_y /= self.workspace_max
        delta_theta /= (2 * np.pi)
        
        motion = torch.FloatTensor([delta_x, delta_y, delta_theta]).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = self.model(inputs, motion)
        
        prediction = output.squeeze().cpu().numpy()
        
        return prediction
    
    def calculate_metrics(self, pred: np.ndarray, target: np.ndarray, threshold: float = 0.5):
        pred_binary = (pred > threshold).astype(np.float32)
        target_binary = target.astype(np.float32)
        
        intersection = (pred_binary * target_binary).sum()
        union = pred_binary.sum() + target_binary.sum() - intersection
        iou = (intersection + 1e-6) / (union + 1e-6)
        
        tp = intersection
        fp = pred_binary.sum() - intersection
        fn = target_binary.sum() - intersection
        
        precision = (tp + 1e-6) / (tp + fp + 1e-6)
        recall = (tp + 1e-6) / (tp + fn + 1e-6)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-6)
        
        correct = ((pred_binary == target_binary).sum())
        total = pred_binary.size
        accuracy = correct / total
        
        return {
            'iou': iou,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'accuracy': accuracy,
            'false_negative_rate': fn / (tp + fn + 1e-6)
        }


# ==================== 顏色定義 ====================

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (200, 200, 200)
LIGHT_GRAY = (240, 240, 240)
BLUE = (59, 130, 246)
GREEN = (16, 185, 129)
RED = (239, 68, 68)
YELLOW = (234, 179, 8)
PURPLE = (168, 85, 247)
ORANGE = (251, 146, 60)
DARK_GRAY = (100, 100, 100)
CYAN = (34, 211, 238)


class InteractiveSweptAreaTester:
    """互動式測試器 - 優化UI版本"""
    
    def __init__(self, model_path: str = 'best_model.pth', workspace_max: float = 700.0):
        pygame.init()

        # 更大的視窗以容納所有元素
        self.width = 1600
        self.height = 900
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("Interactive Swept Area Testing Tool - GT vs NN")

        # 字型
        self.font_title = pygame.font.Font(None, 32)
        self.font_large = pygame.font.Font(None, 28)
        self.font_medium = pygame.font.Font(None, 22)
        self.font_small = pygame.font.Font(None, 18)

        # 優化的布局
        # 左側：工作區 (700x700)
        self.workspace_rect = pygame.Rect(10, 10, 700, 700)

        # 右側：結果顯示 (870x700)
        self.result_rect = pygame.Rect(720, 10, 870, 700)

        # 底部：控制面板 (1580x180)
        self.control_rect = pygame.Rect(10, 720, 1580, 170)

        # 測試模組
        self.gt_generator = GroundTruthGenerator(
            image_size=128,
            workspace_min=0,
            workspace_max=workspace_max  # ⭐ 使用參數
        )

        self.model_tester = ModelTester(model_path, device='cpu', workspace_max=workspace_max)  # ⭐ 傳遞參數
        
        # 狀態
        self.mode = 'DRAW'
        self.shape_vertices = []
        self.shape_center = None
        self.start_config = None
        self.end_config = None
        
        # 測試結果
        self.gt_mask = None
        self.nn_prediction = None
        self.metrics = None
        self.gt_time = None
        self.nn_time = None
        
        # 繪製狀態
        self.temp_vertices = []
        self.rotating_start = False
        self.rotating_end = False
        
        status = "✓ Full version (GT + NN)" if self.model_tester.model_loaded else "⚠️  GT-only mode"
        print(f"Interactive Testing Tool initialized! {status}")
    
    def world_to_screen(self, x: float, y: float) -> Tuple[int, int]:
        """Convert world coordinates (math convention, y-up) to screen coordinates (y-down)"""
        sx = int(self.workspace_rect.x + x)
        # ⭐ Flip Y-axis: training data uses y-up, pygame uses y-down
        sy = int(self.workspace_rect.y + (self.workspace_rect.height - y))
        return sx, sy

    def screen_to_world(self, sx: int, sy: int) -> Tuple[float, float]:
        """Convert screen coordinates (y-down) to world coordinates (math convention, y-up)"""
        x = float(sx - self.workspace_rect.x)
        # ⭐ Flip Y-axis: pygame uses y-down, training data uses y-up
        y = float(self.workspace_rect.height - (sy - self.workspace_rect.y))
        return x, y
    
    def draw_workspace(self):
        """繪製工作區域"""
        pygame.draw.rect(self.screen, WHITE, self.workspace_rect)
        pygame.draw.rect(self.screen, DARK_GRAY, self.workspace_rect, 3)
        
        # 標題
        title = self.font_medium.render("Workspace", True, DARK_GRAY)
        self.screen.blit(title, (self.workspace_rect.x + 10, self.workspace_rect.y - 25))
        
        # 網格
        grid_size = 50
        for i in range(0, 701, grid_size):
            sx, sy = self.world_to_screen(i, 0)
            ex, ey = self.world_to_screen(i, 700)
            pygame.draw.line(self.screen, LIGHT_GRAY, (sx, sy), (ex, ey), 1)
            
            sx, sy = self.world_to_screen(0, i)
            ex, ey = self.world_to_screen(700, i)
            pygame.draw.line(self.screen, LIGHT_GRAY, (sx, sy), (ex, ey), 1)
    
    def draw_shape_at_config(self, config: Config, color: Tuple[int, int, int], 
                            label: str = "", alpha: int = 255):
        """繪製形狀"""
        if not self.shape_vertices or len(self.shape_vertices) < 3:
            return
        
        cos_theta = math.cos(config.theta)
        sin_theta = math.sin(config.theta)
        
        global_vertices = []
        for vx, vy in self.shape_vertices:
            gx = config.x + vx * cos_theta - vy * sin_theta
            gy = config.y + vx * sin_theta + vy * cos_theta
            global_vertices.append((gx, gy))
        
        screen_vertices = [self.world_to_screen(x, y) for x, y in global_vertices]
        
        if alpha < 255:
            surface = pygame.Surface((self.workspace_rect.width, self.workspace_rect.height), pygame.SRCALPHA)
            pygame.draw.polygon(surface, (*color, alpha), 
                              [(x - self.workspace_rect.x, y - self.workspace_rect.y) 
                               for x, y in screen_vertices])
            self.screen.blit(surface, (self.workspace_rect.x, self.workspace_rect.y))
        else:
            pygame.draw.polygon(self.screen, color, screen_vertices)
        
        pygame.draw.polygon(self.screen, BLACK, screen_vertices, 2)
        
        cx, cy = self.world_to_screen(config.x, config.y)
        pygame.draw.circle(self.screen, BLACK, (cx, cy), 5)
        
        arrow_len = 35
        arrow_x = cx + arrow_len * cos_theta
        arrow_y = cy + arrow_len * sin_theta
        pygame.draw.line(self.screen, BLACK, (cx, cy), (arrow_x, arrow_y), 3)
        
        arrow_head_len = 12
        arrow_angle = 0.5
        left_x = arrow_x - arrow_head_len * math.cos(config.theta - arrow_angle)
        left_y = arrow_y - arrow_head_len * math.sin(config.theta - arrow_angle)
        right_x = arrow_x - arrow_head_len * math.cos(config.theta + arrow_angle)
        right_y = arrow_y - arrow_head_len * math.sin(config.theta + arrow_angle)
        
        pygame.draw.line(self.screen, BLACK, (arrow_x, arrow_y), (left_x, left_y), 3)
        pygame.draw.line(self.screen, BLACK, (arrow_x, arrow_y), (right_x, right_y), 3)
        
        if label:
            text = self.font_medium.render(label, True, BLACK)
            bg_rect = text.get_rect()
            bg_rect.x = cx + 20
            bg_rect.y = cy - 30
            bg_rect.inflate_ip(8, 4)
            pygame.draw.rect(self.screen, WHITE, bg_rect)
            pygame.draw.rect(self.screen, BLACK, bg_rect, 1)
            self.screen.blit(text, (cx + 24, cy - 28))
    
    def draw_temp_shape(self):
        """繪製正在繪製的形狀"""
        if len(self.temp_vertices) < 1:
            return
        
        for i, (x, y) in enumerate(self.temp_vertices):
            sx, sy = self.world_to_screen(x, y)
            pygame.draw.circle(self.screen, BLUE, (sx, sy), 6)
            pygame.draw.circle(self.screen, WHITE, (sx, sy), 3)
            text = self.font_small.render(str(i), True, BLACK)
            bg_rect = text.get_rect()
            bg_rect.center = (sx + 15, sy - 15)
            bg_rect.inflate_ip(4, 2)
            pygame.draw.rect(self.screen, WHITE, bg_rect)
            self.screen.blit(text, bg_rect)
        
        if len(self.temp_vertices) >= 2:
            screen_vertices = [self.world_to_screen(x, y) for x, y in self.temp_vertices]
            pygame.draw.lines(self.screen, BLUE, False, screen_vertices, 3)
        
        if len(self.temp_vertices) >= 3:
            sx1, sy1 = self.world_to_screen(*self.temp_vertices[-1])
            sx2, sy2 = self.world_to_screen(*self.temp_vertices[0])
            pygame.draw.line(self.screen, GRAY, (sx1, sy1), (sx2, sy2), 2)
    
    def draw_control_panel(self):
        """繪製控制面板"""
        pygame.draw.rect(self.screen, LIGHT_GRAY, self.control_rect)
        pygame.draw.rect(self.screen, DARK_GRAY, self.control_rect, 3)
        
        # 標題和模式
        title = self.font_title.render("Controls", True, BLACK)
        self.screen.blit(title, (self.control_rect.x + 15, self.control_rect.y + 10))
        
        mode_text = f"Mode: {self.mode}"
        mode_color = GREEN if self.mode == 'DRAW' else (BLUE if self.mode == 'SET_START' else ORANGE)
        mode_surface = self.font_large.render(mode_text, True, mode_color)
        self.screen.blit(mode_surface, (self.control_rect.x + 200, self.control_rect.y + 12))
        
        # 控制說明 - 2列布局
        y_offset = self.control_rect.y + 55
        controls_col1 = [
            ("Left Click", "Add vertex / Set position", BLUE),
            ("Right Click", "Finish shape", BLUE),
            ("Drag Mouse", "Set angle", CYAN),
            ("[S]", "Set START pose", GREEN),
        ]
        
        controls_col2 = [
            ("[E]", "Set END pose", ORANGE),
            ("[T]", "Run TEST (GT + NN)", PURPLE),
            ("[R]", "Reset all", RED),
            ("[Q]", "Quit", RED)
        ]
        
        # 第一列
        for i, (key, desc, color) in enumerate(controls_col1):
            x = self.control_rect.x + 20
            y = y_offset + i * 23
            
            key_text = self.font_medium.render(key, True, color)
            desc_text = self.font_small.render(desc, True, BLACK)
            self.screen.blit(key_text, (x, y))
            self.screen.blit(desc_text, (x + 140, y + 2))
        
        # 第二列
        for i, (key, desc, color) in enumerate(controls_col2):
            x = self.control_rect.x + 420
            y = y_offset + i * 23
            
            key_text = self.font_medium.render(key, True, color)
            desc_text = self.font_small.render(desc, True, BLACK)
            self.screen.blit(key_text, (x, y))
            self.screen.blit(desc_text, (x + 60, y + 2))
        
        # 狀態欄
        status_x = self.control_rect.x + 750
        status_y = self.control_rect.y + 55
        
        status_items = []
        if self.shape_vertices:
            status_items.append((f"✓ Shape: {len(self.shape_vertices)} vertices", GREEN))
        else:
            status_items.append(("○ No shape", GRAY))
        
        if self.start_config:
            text = f"✓ Start: ({self.start_config.x:.0f}, {self.start_config.y:.0f}, {math.degrees(self.start_config.theta):.0f}°)"
            status_items.append((text, GREEN))
        else:
            status_items.append(("○ No start config", GRAY))
        
        if self.end_config:
            text = f"✓ End: ({self.end_config.x:.0f}, {self.end_config.y:.0f}, {math.degrees(self.end_config.theta):.0f}°)"
            status_items.append((text, GREEN))
        else:
            status_items.append(("○ No end config", GRAY))
        
        for i, (text, color) in enumerate(status_items):
            surface = self.font_small.render(text, True, color)
            self.screen.blit(surface, (status_x, status_y + i * 23))
    
    def draw_results(self):
        """繪製測試結果 - 優化布局"""
        pygame.draw.rect(self.screen, WHITE, self.result_rect)
        pygame.draw.rect(self.screen, DARK_GRAY, self.result_rect, 3)
        
        mode_str = "GT vs NN" if self.model_tester.model_loaded else "GT Only"
        title = self.font_title.render(f"Results ({mode_str})", True, BLACK)
        self.screen.blit(title, (self.result_rect.x + 15, self.result_rect.y + 10))
        
        if self.gt_mask is None:
            hint_text = self.font_large.render("Press [T] to run test", True, GRAY)
            self.screen.blit(hint_text, 
                           (self.result_rect.x + 280, self.result_rect.y + 320))
            return
        
        # 優化的圖片尺寸和間距
        img_size = 240
        margin = 25
        top_margin = 55
        
        # 第一行：三個預測結果
        y_pos = self.result_rect.y + top_margin
        
        # Ground Truth
        if self.gt_mask is not None:
            x_pos = self.result_rect.x + margin
            gt_surface = self.mask_to_surface(self.gt_mask, img_size, img_size)
            
            # 添加邊框
            border_rect = pygame.Rect(x_pos - 2, y_pos - 2, img_size + 4, img_size + 4)
            pygame.draw.rect(self.screen, RED, border_rect, 2)
            
            self.screen.blit(gt_surface, (x_pos, y_pos))
            
            label = self.font_medium.render("Ground Truth", True, RED)
            label_rect = label.get_rect()
            label_rect.centerx = x_pos + img_size // 2
            label_rect.y = y_pos + img_size + 8
            self.screen.blit(label, label_rect)
        
        # Neural Network Prediction
        if self.nn_prediction is not None:
            x_pos = self.result_rect.x + margin + img_size + margin
            nn_surface = self.mask_to_surface(self.nn_prediction, img_size, img_size, 
                                            is_probability=True)
            
            border_rect = pygame.Rect(x_pos - 2, y_pos - 2, img_size + 4, img_size + 4)
            pygame.draw.rect(self.screen, PURPLE, border_rect, 2)
            
            self.screen.blit(nn_surface, (x_pos, y_pos))
            
            label = self.font_medium.render("NN Prediction", True, PURPLE)
            label_rect = label.get_rect()
            label_rect.centerx = x_pos + img_size // 2
            label_rect.y = y_pos + img_size + 8
            self.screen.blit(label, label_rect)
        
        # NN Binary
        if self.nn_prediction is not None:
            x_pos = self.result_rect.x + margin + 2 * (img_size + margin)
            nn_binary = (self.nn_prediction > 0.5).astype(np.float32)
            nn_surf = self.mask_to_surface(nn_binary, img_size, img_size)
            
            border_rect = pygame.Rect(x_pos - 2, y_pos - 2, img_size + 4, img_size + 4)
            pygame.draw.rect(self.screen, GREEN, border_rect, 2)
            
            self.screen.blit(nn_surf, (x_pos, y_pos))
            
            label = self.font_medium.render("NN (Binary)", True, GREEN)
            label_rect = label.get_rect()
            label_rect.centerx = x_pos + img_size // 2
            label_rect.y = y_pos + img_size + 8
            self.screen.blit(label, label_rect)
        
        # 第二行：差異圖和指標
        y_pos2 = y_pos + img_size + 45
        
        # Difference Map
        if self.gt_mask is not None and self.nn_prediction is not None:
            diff_width = img_size * 2 + margin
            diff_height = 220
            x_pos = self.result_rect.x + margin
            
            diff_surface = self.create_diff_map(self.gt_mask, self.nn_prediction, 
                                               diff_width, diff_height)
            
            border_rect = pygame.Rect(x_pos - 2, y_pos2 - 2, diff_width + 4, diff_height + 4)
            pygame.draw.rect(self.screen, DARK_GRAY, border_rect, 2)
            
            self.screen.blit(diff_surface, (x_pos, y_pos2))
            
            label = self.font_medium.render("Difference Map", True, BLACK)
            self.screen.blit(label, (x_pos, y_pos2 + diff_height + 8))
            
            # 圖例
            legend_y = y_pos2 + diff_height + 35
            legend_items = [
                ((255, 255, 255), "Correct (TP)"),
                ((255, 255, 0), "Over-predict (FP)"),
                ((0, 100, 255), "Miss (FN)")
            ]
            
            for i, (color, text) in enumerate(legend_items):
                x = x_pos + i * 200
                pygame.draw.rect(self.screen, color, (x, legend_y, 25, 20))
                pygame.draw.rect(self.screen, BLACK, (x, legend_y, 25, 20), 1)
                label = self.font_small.render(text, True, BLACK)
                self.screen.blit(label, (x + 30, legend_y + 2))
        
        # 指標面板
        if self.metrics is not None:
            metrics_x = self.result_rect.x + margin + diff_width + margin + 20
            metrics_y = y_pos2
            
            # 背景框
            metrics_bg = pygame.Rect(metrics_x - 10, metrics_y - 10, 250, 350)
            pygame.draw.rect(self.screen, LIGHT_GRAY, metrics_bg)
            pygame.draw.rect(self.screen, DARK_GRAY, metrics_bg, 2)
            
            title = self.font_large.render("Metrics", True, BLACK)
            self.screen.blit(title, (metrics_x, metrics_y))
            
            metrics_y += 35
            line_height = 28
            
            # IoU
            iou_val = self.metrics['iou']
            iou_color = GREEN if iou_val >= 0.85 else (ORANGE if iou_val >= 0.75 else RED)
            text = self.font_medium.render(f"IoU:", True, BLACK)
            self.screen.blit(text, (metrics_x, metrics_y))
            value = self.font_medium.render(f"{iou_val:.4f}", True, iou_color)
            self.screen.blit(value, (metrics_x + 130, metrics_y))
            metrics_y += line_height
            
            # Precision
            text = self.font_medium.render(f"Precision:", True, BLACK)
            self.screen.blit(text, (metrics_x, metrics_y))
            value = self.font_medium.render(f"{self.metrics['precision']:.4f}", True, BLACK)
            self.screen.blit(value, (metrics_x + 130, metrics_y))
            metrics_y += line_height
            
            # Recall
            text = self.font_medium.render(f"Recall:", True, BLACK)
            self.screen.blit(text, (metrics_x, metrics_y))
            value = self.font_medium.render(f"{self.metrics['recall']:.4f}", True, BLACK)
            self.screen.blit(value, (metrics_x + 130, metrics_y))
            metrics_y += line_height
            
            # F1
            text = self.font_medium.render(f"F1 Score:", True, BLACK)
            self.screen.blit(text, (metrics_x, metrics_y))
            value = self.font_medium.render(f"{self.metrics['f1']:.4f}", True, BLACK)
            self.screen.blit(value, (metrics_x + 130, metrics_y))
            metrics_y += line_height
            
            # FNR
            fnr_val = self.metrics['false_negative_rate']
            fnr_color = GREEN if fnr_val <= 0.1 else RED
            text = self.font_medium.render(f"FNR:", True, BLACK)
            self.screen.blit(text, (metrics_x, metrics_y))
            value = self.font_medium.render(f"{fnr_val:.4f}", True, fnr_color)
            self.screen.blit(value, (metrics_x + 130, metrics_y))
            metrics_y += line_height + 10
            
            # 時間
            pygame.draw.line(self.screen, DARK_GRAY, 
                           (metrics_x, metrics_y), 
                           (metrics_x + 220, metrics_y), 2)
            metrics_y += 15
            
            text = self.font_medium.render(f"GT Time:", True, BLACK)
            self.screen.blit(text, (metrics_x, metrics_y))
            value = self.font_small.render(f"{self.gt_time:.2f} ms", True, PURPLE)
            self.screen.blit(value, (metrics_x + 110, metrics_y + 2))
            metrics_y += line_height
            
            text = self.font_medium.render(f"NN Time:", True, BLACK)
            self.screen.blit(text, (metrics_x, metrics_y))
            value = self.font_small.render(f"{self.nn_time:.2f} ms", True, PURPLE)
            self.screen.blit(value, (metrics_x + 110, metrics_y + 2))
            metrics_y += line_height
            
            if self.nn_time > 0:
                speedup = self.gt_time / self.nn_time
                speedup_color = GREEN if speedup >= 10 else ORANGE
                text = self.font_medium.render(f"Speedup:", True, BLACK)
                self.screen.blit(text, (metrics_x, metrics_y))
                value = self.font_large.render(f"{speedup:.1f}x", True, speedup_color)
                self.screen.blit(value, (metrics_x + 110, metrics_y - 2))
                metrics_y += line_height + 15
            
            # 評分
            if iou_val >= 0.90:
                grade = "⭐⭐⭐⭐⭐"
                grade_text = "Excellent"
                grade_color = GREEN
            elif iou_val >= 0.85:
                grade = "⭐⭐⭐⭐"
                grade_text = "Very Good"
                grade_color = GREEN
            elif iou_val >= 0.80:
                grade = "⭐⭐⭐"
                grade_text = "Good"
                grade_color = BLUE
            elif iou_val >= 0.70:
                grade = "⭐⭐"
                grade_text = "Acceptable"
                grade_color = ORANGE
            else:
                grade = "⭐"
                grade_text = "Poor"
                grade_color = RED
            
            grade_surface = self.font_large.render(grade_text, True, grade_color)
            grade_rect = grade_surface.get_rect()
            grade_rect.centerx = metrics_x + 110
            self.screen.blit(grade_surface, grade_rect)
            
            stars = self.font_medium.render(grade, True, grade_color)
            stars_rect = stars.get_rect()
            stars_rect.centerx = metrics_x + 110
            stars_rect.y = grade_rect.bottom + 5
            self.screen.blit(stars, stars_rect)
    
    def mask_to_surface(self, mask: np.ndarray, width: int, height: int, 
                       is_probability: bool = False) -> pygame.Surface:
        """將 mask 轉換為 pygame surface"""
        surface = pygame.Surface((width, height))
        
        if CV2_AVAILABLE:
            import cv2
            resized = cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR if is_probability else cv2.INTER_NEAREST)
        else:
            h, w = mask.shape
            resized = np.array([[mask[int(i*h/height), int(j*w/width)] 
                               for j in range(width)] for i in range(height)])
        
        if is_probability:
            colored = np.zeros((height, width, 3), dtype=np.uint8)
            colored[:, :, 0] = (resized * 255).astype(np.uint8)
            colored[:, :, 1] = ((1 - resized) * 128).astype(np.uint8)
        else:
            colored = np.zeros((height, width, 3), dtype=np.uint8)
            colored[:, :, 0] = (resized * 255).astype(np.uint8)
        
        pygame.surfarray.blit_array(surface, colored.swapaxes(0, 1))
        return surface
    
    def create_diff_map(self, gt_mask: np.ndarray, pred: np.ndarray, 
                       width: int, height: int) -> pygame.Surface:
        """創建差異圖"""
        surface = pygame.Surface((width, height))
        
        if CV2_AVAILABLE:
            import cv2
            gt_resized = cv2.resize(gt_mask, (width, height), interpolation=cv2.INTER_NEAREST)
            pred_resized = cv2.resize((pred > 0.5).astype(np.float32), (width, height), 
                                     interpolation=cv2.INTER_NEAREST)
        else:
            h, w = gt_mask.shape
            gt_resized = np.array([[gt_mask[int(i*h/height), int(j*w/width)] 
                                  for j in range(width)] for i in range(height)])
            pred_binary = (pred > 0.5).astype(np.float32)
            pred_resized = np.array([[pred_binary[int(i*h/height), int(j*w/width)] 
                                    for j in range(width)] for i in range(height)])
        
        colored = np.zeros((height, width, 3), dtype=np.uint8)
        
        tp = (pred_resized * gt_resized).astype(bool)
        colored[tp] = [255, 255, 255]
        
        fp = (pred_resized * (1 - gt_resized)).astype(bool)
        colored[fp] = [255, 255, 0]
        
        fn = ((1 - pred_resized) * gt_resized).astype(bool)
        colored[fn] = [0, 100, 255]
        
        pygame.surfarray.blit_array(surface, colored.swapaxes(0, 1))
        return surface
    
    def finalize_shape(self):
        """完成形狀繪製"""
        if len(self.temp_vertices) < 3:
            print("Need at least 3 vertices!")
            return
        
        cx = sum(x for x, y in self.temp_vertices) / len(self.temp_vertices)
        cy = sum(y for x, y in self.temp_vertices) / len(self.temp_vertices)
        self.shape_center = (cx, cy)
        
        self.shape_vertices = [(x - cx, y - cy) for x, y in self.temp_vertices]
        self.temp_vertices = []
        self.mode = 'DRAW'
        
        print(f"✓ Shape created with {len(self.shape_vertices)} vertices")
    
    def run_test(self):
        """執行測試"""
        if not self.shape_vertices:
            print("⚠️  No shape defined!")
            return

        if not self.start_config or not self.end_config:
            print("⚠️  Need both start and end configs!")
            return

        print("\n" + "="*50)
        print("Running test...")

        # ⭐ 輸出剛體頂點座標和姿態信息
        print("\n📐 Shape Vertices (local coordinates):")
        for i, (vx, vy) in enumerate(self.shape_vertices):
            print(f"  Vertex {i}: ({vx:7.2f}, {vy:7.2f})")

        print(f"\n📍 Start Pose:")
        print(f"  Position: ({self.start_config.x:7.2f}, {self.start_config.y:7.2f})")
        print(f"  Angle:    {np.degrees(self.start_config.theta):7.2f}° ({self.start_config.theta:.4f} rad)")

        print(f"\n📍 End Pose:")
        print(f"  Position: ({self.end_config.x:7.2f}, {self.end_config.y:7.2f})")
        print(f"  Angle:    {np.degrees(self.end_config.theta):7.2f}° ({self.end_config.theta:.4f} rad)")

        # 計算 delta
        dx = self.end_config.x - self.start_config.x
        dy = self.end_config.y - self.start_config.y
        dtheta = self.end_config.theta - self.start_config.theta
        distance = np.sqrt(dx**2 + dy**2)

        print(f"\n📊 Delta (Motion):")
        print(f"  Δx:       {dx:7.2f}")
        print(f"  Δy:       {dy:7.2f}")
        print(f"  Δθ:       {np.degrees(dtheta):7.2f}° ({dtheta:.4f} rad)")
        print(f"  Distance: {distance:7.2f}")
        print()

        # Ground Truth
        print("Generating Ground Truth...")
        gt_start = time.time()
        gt_data = self.gt_generator.generate_ground_truth(
            self.shape_vertices,
            self.start_config,
            self.end_config,
            interpolation_steps=150
        )
        self.gt_time = (time.time() - gt_start) * 1000
        self.gt_mask = gt_data['swept_mask']
        
        # Neural Network
        if self.model_tester.model_loaded:
            print("Running Neural Network...")
            nn_start = time.time()
            self.nn_prediction = self.model_tester.predict(
                gt_data['start_mask'],
                gt_data['end_mask'],
                self.start_config,
                self.end_config
            )
            self.nn_time = (time.time() - nn_start) * 1000
            
            # 計算指標
            self.metrics = self.model_tester.calculate_metrics(
                self.nn_prediction, 
                self.gt_mask
            )
            
            print(f"✓ Test complete!")
            print(f"  IoU: {self.metrics['iou']:.4f}")
            print(f"  GT Time: {self.gt_time:.2f} ms")
            print(f"  NN Time: {self.nn_time:.2f} ms")
            print(f"  Speedup: {self.gt_time/self.nn_time:.1f}x")
        else:
            print("⚠️  Model not loaded - only GT generated")
            self.nn_prediction = None
            self.nn_time = 0
            self.metrics = None
        
        print("="*50 + "\n")
    
    def reset(self):
        """重置所有狀態"""
        self.mode = 'DRAW'
        self.shape_vertices = []
        self.shape_center = None
        self.start_config = None
        self.end_config = None
        self.temp_vertices = []
        self.gt_mask = None
        self.nn_prediction = None
        self.metrics = None
        self.gt_time = None
        self.nn_time = None
        print("✓ Reset complete")
    
    def handle_events(self):
        """處理事件"""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q:
                    return False
                elif event.key == pygame.K_r:
                    self.reset()
                elif event.key == pygame.K_s:
                    if self.shape_vertices:
                        self.mode = 'SET_START'
                        print("Click to set START position, drag to set angle")
                elif event.key == pygame.K_e:
                    if self.shape_vertices:
                        self.mode = 'SET_END'
                        print("Click to set END position, drag to set angle")
                elif event.key == pygame.K_t:
                    self.run_test()
            
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    if self.workspace_rect.collidepoint(event.pos):
                        if self.mode == 'DRAW':
                            wx, wy = self.screen_to_world(*event.pos)
                            self.temp_vertices.append((wx, wy))
                        elif self.mode == 'SET_START':
                            self.rotating_start = True
                            wx, wy = self.screen_to_world(*event.pos)
                            self.start_config = Config(wx, wy, 0)
                        elif self.mode == 'SET_END':
                            self.rotating_end = True
                            wx, wy = self.screen_to_world(*event.pos)
                            self.end_config = Config(wx, wy, 0)
                
                elif event.button == 3:
                    if self.mode == 'DRAW' and len(self.temp_vertices) >= 3:
                        self.finalize_shape()
            
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    self.rotating_start = False
                    self.rotating_end = False
                    if self.mode in ['SET_START', 'SET_END']:
                        self.mode = 'DRAW'
            
            elif event.type == pygame.MOUSEMOTION:
                if self.rotating_start and self.start_config:
                    wx, wy = self.screen_to_world(*event.pos)
                    dx = wx - self.start_config.x
                    dy = wy - self.start_config.y
                    theta = math.atan2(dy, dx)
                    self.start_config.theta = theta
                
                elif self.rotating_end and self.end_config:
                    wx, wy = self.screen_to_world(*event.pos)
                    dx = wx - self.end_config.x
                    dy = wy - self.end_config.y
                    theta = math.atan2(dy, dx)
                    self.end_config.theta = theta
        
        return True
    
    def run(self):
        """主循環"""
        clock = pygame.time.Clock()
        running = True
        
        print("\n" + "="*50)
        print("Interactive Swept Area Testing Tool")
        print("Ground Truth vs Neural Network")
        print("="*50)
        print("\nInstructions:")
        print("1. Click to draw shape vertices (at least 3)")
        print("2. Right-click to finish shape")
        print("3. Press [S] and click+drag to set START pose")
        print("4. Press [E] and click+drag to set END pose")
        print("5. Press [T] to run test (GT + NN comparison)")
        print("6. Press [R] to reset")
        print("="*50 + "\n")
        
        while running:
            running = self.handle_events()
            
            self.screen.fill(GRAY)
            self.draw_workspace()
            
            if self.shape_vertices:
                if self.start_config:
                    self.draw_shape_at_config(self.start_config, GREEN, "START", alpha=120)
                if self.end_config:
                    self.draw_shape_at_config(self.end_config, ORANGE, "END", alpha=120)
            
            self.draw_temp_shape()
            self.draw_control_panel()
            self.draw_results()
            
            pygame.display.flip()
            clock.tick(60)
        
        pygame.quit()
        print("\n✓ Application closed")


def main():
    """主程式"""
    model_path = 'best_model.pth'
    workspace_max = 700.0  # ⭐ workspace 最大值（可配置）

    if not os.path.exists(model_path):
        print(f"\n⚠️  Warning: Model file '{model_path}' not found!")
        print("Running in GT-only mode.\n")

    tester = InteractiveSweptAreaTester(model_path, workspace_max)
    tester.run()


if __name__ == '__main__':
    main()