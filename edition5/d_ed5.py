"""
Interactive Swept Area Testing Tool - Edition 5
互動式測試工具 - 使用 Dynamic Scaling Architecture

Edition 5 特點：
⭐ 動態縮放架構 - 物體總是占據圖像的固定比例
⭐ 真正的尺度不變性
⭐ 可以處理任意尺度的物體和運動
"""

import pygame
import numpy as np
import math
import time
import os
import sys
from typing import List, Tuple, Optional, Dict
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
        from train_swept_area_net_ed5 import SimpleUNet
        MODEL_AVAILABLE = True
        print("✓ Model definition loaded from train_swept_area_net_ed5.py")
    except ImportError:
        print("⚠️  Warning: Could not import SimpleUNet from train_swept_area_net_ed5.py")


# ==================== 顏色定義 ====================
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
    """Ground Truth 生成器 - 用於對比顯示"""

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
                             interpolation_steps: int = 150,
                             use_dynamic_scaling: bool = False,
                             dynamic_scaling_helper: 'DynamicScalingHelper' = None) -> Dict:
        """生成 Ground Truth

        Args:
            use_dynamic_scaling: 是否使用动态缩放（Edition 5）
            dynamic_scaling_helper: 动态缩放辅助器
        """

        polygon = Polygon(0, 0, 0, shape_vertices)

        # Edition 5: 使用动态缩放
        if use_dynamic_scaling and dynamic_scaling_helper:
            # 获取起始和结束的全局顶点
            polygon.set_config(start_config)
            start_vertices = polygon.get_global_vertices()

            polygon.set_config(end_config)
            end_vertices = polygon.get_global_vertices()

            # 计算联合 bounding box 和缩放因子
            combined_bbox = dynamic_scaling_helper.compute_combined_bbox(start_vertices, end_vertices)
            scale_factor = dynamic_scaling_helper.compute_scale_factor(combined_bbox)
            center_x = combined_bbox['center_x']
            center_y = combined_bbox['center_y']

            # 使用动态缩放生成 masks
            start_mask = dynamic_scaling_helper.polygon_to_mask(
                start_vertices, center_x, center_y, scale_factor
            )
            end_mask = dynamic_scaling_helper.polygon_to_mask(
                end_vertices, center_x, center_y, scale_factor
            )

            # 生成 swept area（动态缩放空间）
            path = self.interpolate_path(start_config, end_config, interpolation_steps)
            swept_mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)

            for config in path:
                polygon.set_config(config)
                vertices = polygon.get_global_vertices()
                mask = dynamic_scaling_helper.polygon_to_mask(
                    vertices, center_x, center_y, scale_factor
                )
                swept_mask = np.maximum(swept_mask, mask)

            return {
                'start_mask': start_mask,
                'end_mask': end_mask,
                'swept_mask': swept_mask,
                'scaling_info': {
                    'bbox': combined_bbox,
                    'scale_factor': scale_factor,
                    'center_x': center_x,
                    'center_y': center_y
                }
            }

        # 原始固定坐标系统方法
        # 生成 swept area
        swept_mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        path = self.interpolate_path(start_config, end_config, interpolation_steps)

        for config in path:
            polygon.set_config(config)
            vertices = polygon.get_global_vertices()
            mask = self.polygon_to_mask(vertices)
            swept_mask = np.maximum(swept_mask, mask)

        # 生成 start 和 end masks
        polygon.set_config(start_config)
        start_mask = self.polygon_to_mask(polygon.get_global_vertices())

        polygon.set_config(end_config)
        end_mask = self.polygon_to_mask(polygon.get_global_vertices())

        return {
            'start_mask': start_mask,
            'end_mask': end_mask,
            'swept_mask': swept_mask
        }


class DynamicScalingHelper:
    """
    Edition 5 核心：動態縮放輔助類
    用於測試時的縮放和還原
    """

    def __init__(self, image_size: int = 128, target_object_ratio: float = 0.6):
        self.image_size = image_size
        self.target_object_ratio = target_object_ratio
        self.target_size_pixels = int(image_size * target_object_ratio)

    def compute_bounding_box(self, vertices: List[Tuple[float, float]]) -> Dict:
        """計算 bounding box"""
        xs = [v[0] for v in vertices]
        ys = [v[1] for v in vertices]

        return {
            'min_x': min(xs),
            'max_x': max(xs),
            'min_y': min(ys),
            'max_y': max(ys),
            'width': max(xs) - min(xs),
            'height': max(ys) - min(ys),
            'center_x': (min(xs) + max(xs)) / 2,
            'center_y': (min(ys) + max(ys)) / 2
        }

    def compute_combined_bbox(self, start_vertices: List[Tuple[float, float]],
                              end_vertices: List[Tuple[float, float]]) -> Dict:
        """計算聯合 bounding box"""
        all_vertices = start_vertices + end_vertices
        return self.compute_bounding_box(all_vertices)

    def compute_scale_factor(self, combined_bbox: Dict) -> float:
        """計算縮放因子"""
        actual_size = max(combined_bbox['width'], combined_bbox['height'])
        scale_factor = self.target_size_pixels / (actual_size + 1e-6)
        return scale_factor

    def world_to_pixel(self, x: float, y: float,
                       center_x: float, center_y: float,
                       scale_factor: float) -> Tuple[int, int]:
        """動態坐標變換"""
        dx = x - center_x
        dy = y - center_y

        dx_scaled = dx * scale_factor
        dy_scaled = dy * scale_factor

        px = int(self.image_size / 2 + dx_scaled)
        py = int(self.image_size / 2 - dy_scaled)

        px = np.clip(px, 0, self.image_size - 1)
        py = np.clip(py, 0, self.image_size - 1)

        return px, py

    def polygon_to_mask(self, vertices: List[Tuple[float, float]],
                       center_x: float, center_y: float,
                       scale_factor: float) -> np.ndarray:
        """將多邊形轉換為 mask（使用動態縮放）"""
        mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)

        pixel_vertices = [
            self.world_to_pixel(x, y, center_x, center_y, scale_factor)
            for x, y in vertices
        ]

        if len(pixel_vertices) < 3:
            return mask

        mask = self._fill_polygon(mask, pixel_vertices)
        return mask

    def _fill_polygon(self, mask: np.ndarray, vertices: List[Tuple[int, int]]) -> np.ndarray:
        """掃描線填充多邊形"""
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


class ModelTester:
    """模型測試器 - Edition 5 (Dynamic Scaling)"""

    def __init__(self, model_path: str, device: str = 'cpu'):
        self.device = device
        self.model = None
        self.model_loaded = False
        self.scaling_helper = DynamicScalingHelper(image_size=128, target_object_ratio=0.6)

        if not MODEL_AVAILABLE:
            print("⚠️  Model definition not available")
            return

        if not os.path.exists(model_path):
            print(f"⚠️  Model file not found: {model_path}")
            return

        try:
            print(f"Loading Edition 5 model from {model_path}...")
            self.model = SimpleUNet(in_channels=2).to(device)
            checkpoint = torch.load(model_path, map_location=device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            self.model_loaded = True

            print(f"✓ Model loaded successfully!")
            print(f"  Edition: {checkpoint.get('edition', 'N/A')}")
            val_iou = checkpoint.get('val_iou', 'N/A')
            if val_iou != 'N/A':
                print(f"  Validation IoU: {val_iou:.4f}")

            # Warmup - 第一次推理會比較慢，先 warmup 避免影響測試
            print("Warming up model...")
            dummy_input = torch.randn(1, 2, 128, 128).to(device)
            dummy_motion = torch.randn(1, 3).to(device)
            with torch.no_grad():
                _ = self.model(dummy_input, dummy_motion)
            print("✓ Model warmup completed")
        except Exception as e:
            print(f"⚠️  Error loading model: {e}")

    def predict(self, shape_vertices: List[Tuple[float, float]],
                start_config: Config,
                end_config: Config) -> Tuple[np.ndarray, Dict]:
        """
        使用模型預測 swept area - Edition 5 Dynamic Scaling

        Returns:
            prediction: 預測的 swept area mask (128x128)
            debug_info: 調試信息（包含縮放參數）
        """
        if not self.model_loaded:
            return np.zeros((128, 128), dtype=np.float32), {}

        # 1. 獲取全局頂點
        polygon = Polygon(0, 0, 0, shape_vertices)

        polygon.set_config(start_config)
        start_vertices = polygon.get_global_vertices()

        polygon.set_config(end_config)
        end_vertices = polygon.get_global_vertices()

        # 2. ⭐ 計算聯合 bounding box
        combined_bbox = self.scaling_helper.compute_combined_bbox(start_vertices, end_vertices)

        # 3. ⭐ 計算動態縮放因子
        scale_factor = self.scaling_helper.compute_scale_factor(combined_bbox)

        # 4. 使用動態縮放生成輸入 masks
        center_x = combined_bbox['center_x']
        center_y = combined_bbox['center_y']

        start_mask = self.scaling_helper.polygon_to_mask(
            start_vertices, center_x, center_y, scale_factor
        )
        end_mask = self.scaling_helper.polygon_to_mask(
            end_vertices, center_x, center_y, scale_factor
        )

        # 5. 準備網絡輸入
        inputs = torch.stack([
            torch.FloatTensor(start_mask),
            torch.FloatTensor(end_mask)
        ]).unsqueeze(0).to(self.device)  # [1, 2, H, W]

        # 計算運動 delta（歸一化到 bbox）
        delta_x = end_config.x - start_config.x
        delta_y = end_config.y - start_config.y
        delta_theta = end_config.theta - start_config.theta
        delta_theta = np.arctan2(np.sin(delta_theta), np.cos(delta_theta))

        bbox_size = max(combined_bbox['width'], combined_bbox['height'])
        delta_x_normalized = delta_x / (bbox_size + 1e-6)
        delta_y_normalized = delta_y / (bbox_size + 1e-6)
        delta_theta_normalized = delta_theta / np.pi

        motion = torch.FloatTensor([delta_x_normalized, delta_y_normalized, delta_theta_normalized]).unsqueeze(0).to(self.device)

        # 6. 推論
        with torch.no_grad():
            output = self.model(inputs, motion)

        # 7. 轉回 numpy
        prediction = output.squeeze().cpu().numpy()

        # 調試信息
        debug_info = {
            'combined_bbox': combined_bbox,
            'scale_factor': scale_factor,
            'center_x': center_x,
            'center_y': center_y,
            'bbox_size': bbox_size,
            'delta_x': delta_x,
            'delta_y': delta_y,
            'delta_theta': np.degrees(delta_theta)
        }

        return prediction, debug_info


class InteractiveSweptAreaTester:
    """互動式測試器 - Edition 5 (Dynamic Scaling Architecture)"""

    def __init__(self, model_path: str = 'best_model_ed5.pth', workspace_max: float = 700.0):
        pygame.init()

        self.width = 1600
        self.height = 900
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("Interactive Swept Area Testing Tool - Edition 5 (Dynamic Scaling)")

        # 字型
        self.font_title = pygame.font.Font(None, 32)
        self.font_large = pygame.font.Font(None, 28)
        self.font_medium = pygame.font.Font(None, 22)
        self.font_small = pygame.font.Font(None, 18)

        # 布局
        self.workspace_rect = pygame.Rect(10, 10, 700, 700)
        self.result_rect = pygame.Rect(720, 10, 870, 700)
        self.control_rect = pygame.Rect(10, 720, 1580, 170)

        # 測試模組
        self.gt_generator = GroundTruthGenerator(
            image_size=128,
            workspace_min=0,
            workspace_max=workspace_max
        )

        self.model_tester = ModelTester(model_path, device='cpu')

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
        self.debug_info = None

        # 繪製狀態
        self.temp_vertices = []
        self.rotating_start = False
        self.rotating_end = False

        status = "✓ Edition 5 (GT + NN, Dynamic Scaling)" if self.model_tester.model_loaded else "⚠️  GT-only mode"
        print(f"Interactive Testing Tool initialized! {status}")

    def world_to_screen(self, x: float, y: float) -> Tuple[int, int]:
        """Convert world coordinates to screen coordinates"""
        sx = int(self.workspace_rect.x + x)
        sy = int(self.workspace_rect.y + (self.workspace_rect.height - y))
        return sx, sy

    def screen_to_world(self, sx: int, sy: int) -> Tuple[float, float]:
        """Convert screen coordinates to world coordinates"""
        x = float(sx - self.workspace_rect.x)
        y = float(self.workspace_rect.height - (sy - self.workspace_rect.y))
        return x, y

    def draw_workspace(self):
        """繪製工作區域"""
        pygame.draw.rect(self.screen, WHITE, self.workspace_rect)
        pygame.draw.rect(self.screen, DARK_GRAY, self.workspace_rect, 3)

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
            self.screen.blit(text, (sx + 10, sy - 10))

        if len(self.temp_vertices) >= 2:
            screen_verts = [self.world_to_screen(x, y) for x, y in self.temp_vertices]
            pygame.draw.lines(self.screen, BLUE, False, screen_verts, 2)

            sx, sy = self.world_to_screen(self.temp_vertices[-1][0], self.temp_vertices[-1][1])
            sx0, sy0 = self.world_to_screen(self.temp_vertices[0][0], self.temp_vertices[0][1])
            pygame.draw.line(self.screen, LIGHT_GRAY, (sx, sy), (sx0, sy0), 1)

    def draw_results(self):
        """繪製結果區域"""
        pygame.draw.rect(self.screen, WHITE, self.result_rect)
        pygame.draw.rect(self.screen, DARK_GRAY, self.result_rect, 3)

        title = self.font_medium.render("Results - Edition 5 (Dynamic Scaling)", True, DARK_GRAY)
        self.screen.blit(title, (self.result_rect.x + 10, self.result_rect.y - 25))

        if self.gt_mask is None:
            text = self.font_medium.render("Run test to see results", True, DARK_GRAY)
            self.screen.blit(text, (self.result_rect.x + 250, self.result_rect.y + 300))
            return

        # 2x3 grid: GT Start/End/Swept | NN Pred/Binary/Diff
        cell_w = 280
        cell_h = 200

        # Ground Truth (Dynamic Scaling Space)
        self._draw_mask(self.gt_mask['start_mask'], self.result_rect.x + 10, self.result_rect.y + 10,
                       cell_w, cell_h, "Start")
        self._draw_mask(self.gt_mask['end_mask'], self.result_rect.x + 10 + cell_w + 10, self.result_rect.y + 10,
                       cell_w, cell_h, "End")
        self._draw_mask(self.gt_mask['swept_mask'], self.result_rect.x + 10 + 2*(cell_w + 10), self.result_rect.y + 10,
                       cell_w, cell_h, "GT Swept")

        # Neural Network (Dynamic Scaling Space)
        if self.nn_prediction is not None:
            self._draw_mask(self.nn_prediction, self.result_rect.x + 10, self.result_rect.y + cell_h + 25,
                           cell_w, cell_h, "NN Predict", heatmap=True)

            pred_binary = (self.nn_prediction > 0.5).astype(np.uint8)
            self._draw_mask(pred_binary, self.result_rect.x + 10 + cell_w + 10, self.result_rect.y + cell_h + 25,
                           cell_w, cell_h, "NN Binary")

            # Difference map
            self._draw_difference(self.gt_mask['swept_mask'], pred_binary,
                                self.result_rect.x + 10 + 2*(cell_w + 10), self.result_rect.y + cell_h + 25,
                                cell_w, cell_h)

        # Metrics (更紧凑的布局)
        y_offset = self.result_rect.y + 2*cell_h + 60
        if self.metrics:
            # 第一行：IoU, Precision, Recall
            metrics_line1 = [
                f"IoU: {self.metrics['iou']:.4f}",
                f"Prec: {self.metrics['precision']:.4f}",
                f"Recall: {self.metrics['recall']:.4f}",
            ]
            for i, line in enumerate(metrics_line1):
                text = self.font_small.render(line, True, BLACK)
                self.screen.blit(text, (self.result_rect.x + 10 + i * 290, y_offset))

            # 第二行：F1, GT Time, NN Time
            metrics_line2 = [
                f"F1: {self.metrics['f1']:.4f}",
                f"GT: {self.gt_time:.1f}ms" if self.gt_time else "",
                f"NN: {self.nn_time:.1f}ms" if self.nn_time else "",
            ]
            for i, line in enumerate(metrics_line2):
                if line:
                    text = self.font_small.render(line, True, BLACK)
                    self.screen.blit(text, (self.result_rect.x + 10 + i * 290, y_offset + 22))

        # Edition 5 Dynamic Scaling Info (紧凑版)
        if self.debug_info:
            y_offset += 55
            # 标题
            text = self.font_small.render("⭐ Dynamic Scaling:", True, PURPLE)
            self.screen.blit(text, (self.result_rect.x + 10, y_offset))

            # 信息行
            info_lines = [
                f"BBox: {self.debug_info.get('bbox_size', 0):.1f}mm | Scale: {self.debug_info.get('scale_factor', 0):.4f}",
                f"Motion: Δx={self.debug_info.get('delta_x', 0):.1f}, Δy={self.debug_info.get('delta_y', 0):.1f}, Δθ={self.debug_info.get('delta_theta', 0):.1f}°"
            ]
            for i, line in enumerate(info_lines):
                text = self.font_small.render(line, True, DARK_GRAY)
                self.screen.blit(text, (self.result_rect.x + 10, y_offset + 22 + i * 20))

    def _draw_mask(self, mask: np.ndarray, x: int, y: int, w: int, h: int, label: str, heatmap: bool = False):
        """繪製單個 mask"""
        # 標題
        text = self.font_small.render(label, True, BLACK)
        self.screen.blit(text, (x, y - 18))

        # Mask
        mask_h, mask_w = mask.shape
        scale_x = w / mask_w
        scale_y = h / mask_h
        scale = min(scale_x, scale_y)

        display_w = int(mask_w * scale)
        display_h = int(mask_h * scale)

        if heatmap:
            # 熱力圖
            colored = (mask * 255).astype(np.uint8)
            colored = cv2.applyColorMap(colored, cv2.COLORMAP_HOT) if CV2_AVAILABLE else np.stack([colored]*3, axis=-1)
            colored = cv2.resize(colored, (display_w, display_h), interpolation=cv2.INTER_NEAREST) if CV2_AVAILABLE else colored
        else:
            # 二值圖
            colored = np.stack([mask * 255] * 3, axis=-1).astype(np.uint8)
            if CV2_AVAILABLE:
                colored = cv2.resize(colored, (display_w, display_h), interpolation=cv2.INTER_NEAREST)

        surf = pygame.surfarray.make_surface(np.transpose(colored, (1, 0, 2)))
        self.screen.blit(surf, (x, y))

        pygame.draw.rect(self.screen, DARK_GRAY, (x, y, display_w, display_h), 1)

    def _draw_difference(self, gt: np.ndarray, pred: np.ndarray, x: int, y: int, w: int, h: int):
        """繪製差異圖"""
        text = self.font_small.render("Diff (W=TP Y=FP B=FN)", True, BLACK)
        self.screen.blit(text, (x, y - 18))

        diff = np.zeros((128, 128, 3), dtype=np.uint8)

        # TP: white
        tp = gt * pred
        diff[..., 0] += tp * 255
        diff[..., 1] += tp * 255
        diff[..., 2] += tp * 255

        # FP: yellow
        fp = pred * (1 - gt)
        diff[..., 0] += fp * 255
        diff[..., 1] += fp * 255

        # FN: blue
        fn = gt * (1 - pred)
        diff[..., 2] += fn * 255

        mask_h, mask_w = 128, 128
        scale_x = w / mask_w
        scale_y = h / mask_h
        scale = min(scale_x, scale_y)

        display_w = int(mask_w * scale)
        display_h = int(mask_h * scale)

        if CV2_AVAILABLE:
            diff = cv2.resize(diff, (display_w, display_h), interpolation=cv2.INTER_NEAREST)

        surf = pygame.surfarray.make_surface(np.transpose(diff, (1, 0, 2)))
        self.screen.blit(surf, (x, y))

        pygame.draw.rect(self.screen, DARK_GRAY, (x, y, display_w, display_h), 1)

    def draw_controls(self):
        """繪製控制區域"""
        pygame.draw.rect(self.screen, WHITE, self.control_rect)
        pygame.draw.rect(self.screen, DARK_GRAY, self.control_rect, 3)

        mode_colors = {
            'DRAW': BLUE,
            'SET_START': GREEN,
            'SET_END': ORANGE
        }

        # Mode indicator
        mode_text = f"Mode: {self.mode}"
        text = self.font_large.render(mode_text, True, mode_colors.get(self.mode, BLACK))
        self.screen.blit(text, (self.control_rect.x + 20, self.control_rect.y + 15))

        # Instructions
        instructions = []
        if self.mode == 'DRAW':
            instructions = [
                "Click to add vertices | ENTER to finish | ESC to clear",
                "After shape: SET START position | Then SET END position | Then RUN TEST"
            ]
        elif self.mode == 'SET_START':
            instructions = [
                "Click to set START position | Drag to rotate | ENTER when done"
            ]
        elif self.mode == 'SET_END':
            instructions = [
                "Click to set END position | Drag to rotate | ENTER when done"
            ]

        y_off = self.control_rect.y + 60
        for inst in instructions:
            text = self.font_small.render(inst, True, DARK_GRAY)
            self.screen.blit(text, (self.control_rect.x + 20, y_off))
            y_off += 25

        # Keyboard shortcuts
        y_off = self.control_rect.y + 120
        shortcuts = [
            "R: Run Test | C: Clear All | Q: Quit",
            "Edition 5: Dynamic Scaling - True Scale Invariance"
        ]
        for shortcut in shortcuts:
            color = PURPLE if "Edition 5" in shortcut else BLACK
            text = self.font_small.render(shortcut, True, color)
            self.screen.blit(text, (self.control_rect.x + 20, y_off))
            y_off += 22

    def run_test(self):
        """執行測試"""
        if not self.shape_vertices or not self.start_config or not self.end_config:
            print("⚠️  Need shape, start config, and end config!")
            return

        print("\n" + "="*60)
        print("Running Test - Edition 5 (Dynamic Scaling)")
        print("="*60)

        # Ground Truth - Edition 5 使用动态缩放
        gt_start = time.time()
        self.gt_mask = self.gt_generator.generate_ground_truth(
            self.shape_vertices, self.start_config, self.end_config, interpolation_steps=150,
            use_dynamic_scaling=True,
            dynamic_scaling_helper=self.model_tester.scaling_helper
        )
        self.gt_time = (time.time() - gt_start) * 1000

        # Neural Network
        if self.model_tester.model_loaded:
            nn_start = time.time()
            self.nn_prediction, self.debug_info = self.model_tester.predict(
                self.shape_vertices, self.start_config, self.end_config
            )
            self.nn_time = (time.time() - nn_start) * 1000

            # Compute metrics
            pred_binary = (self.nn_prediction > 0.5).astype(np.float32)
            gt_binary = self.gt_mask['swept_mask'].astype(np.float32)

            intersection = (pred_binary * gt_binary).sum()
            union = pred_binary.sum() + gt_binary.sum() - intersection
            iou = intersection / (union + 1e-6)

            tp = intersection
            fp = (pred_binary * (1 - gt_binary)).sum()
            fn = ((1 - pred_binary) * gt_binary).sum()

            precision = tp / (tp + fp + 1e-6)
            recall = tp / (tp + fn + 1e-6)
            f1 = 2 * precision * recall / (precision + recall + 1e-6)

            self.metrics = {
                'iou': iou,
                'precision': precision,
                'recall': recall,
                'f1': f1
            }

            print(f"✓ Test completed!")
            print(f"  IoU: {iou:.4f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall: {recall:.4f}")
            print(f"  F1: {f1:.4f}")
            print(f"  GT Time: {self.gt_time:.2f} ms")
            print(f"  NN Time: {self.nn_time:.2f} ms")
            print(f"  Speedup: {self.gt_time / self.nn_time:.1f}x")
            print(f"\n⭐ Dynamic Scaling:")
            print(f"  BBox Size: {self.debug_info.get('bbox_size', 0):.1f} mm")
            print(f"  Scale Factor: {self.debug_info.get('scale_factor', 0):.4f}")

        else:
            print("✓ GT generated (NN not available)")

    def handle_events(self):
        """處理事件"""
        mouse_pos = pygame.mouse.get_pos()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q:
                    return False

                elif event.key == pygame.K_c:
                    # Clear all
                    self.shape_vertices = []
                    self.temp_vertices = []
                    self.start_config = None
                    self.end_config = None
                    self.gt_mask = None
                    self.nn_prediction = None
                    self.metrics = None
                    self.mode = 'DRAW'
                    print("Cleared all")

                elif event.key == pygame.K_r:
                    self.run_test()

                elif event.key == pygame.K_RETURN:
                    if self.mode == 'DRAW' and len(self.temp_vertices) >= 3:
                        # Finish shape
                        cx = sum(v[0] for v in self.temp_vertices) / len(self.temp_vertices)
                        cy = sum(v[1] for v in self.temp_vertices) / len(self.temp_vertices)
                        self.shape_vertices = [(v[0] - cx, v[1] - cy) for v in self.temp_vertices]
                        self.shape_center = (cx, cy)
                        self.temp_vertices = []
                        self.mode = 'SET_START'
                        print(f"✓ Shape defined with {len(self.shape_vertices)} vertices, center at ({cx:.1f}, {cy:.1f})")

                    elif self.mode == 'SET_START' and self.start_config:
                        self.mode = 'SET_END'
                        self.rotating_start = False
                        print(f"✓ Start config set: ({self.start_config.x:.1f}, {self.start_config.y:.1f}, {np.degrees(self.start_config.theta):.1f}°)")

                    elif self.mode == 'SET_END' and self.end_config:
                        self.rotating_end = False
                        print(f"✓ End config set: ({self.end_config.x:.1f}, {self.end_config.y:.1f}, {np.degrees(self.end_config.theta):.1f}°)")
                        print("Ready to run test! Press R")

                elif event.key == pygame.K_ESCAPE:
                    if self.mode == 'DRAW':
                        self.temp_vertices = []

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if self.workspace_rect.collidepoint(mouse_pos):
                    wx, wy = self.screen_to_world(mouse_pos[0], mouse_pos[1])

                    if self.mode == 'DRAW':
                        self.temp_vertices.append((wx, wy))
                        print(f"Added vertex {len(self.temp_vertices)}: ({wx:.1f}, {wy:.1f})")

                    elif self.mode == 'SET_START':
                        self.start_config = Config(wx, wy, 0)
                        self.rotating_start = True

                    elif self.mode == 'SET_END':
                        self.end_config = Config(wx, wy, 0)
                        self.rotating_end = True

            if event.type == pygame.MOUSEMOTION:
                if self.workspace_rect.collidepoint(mouse_pos):
                    wx, wy = self.screen_to_world(mouse_pos[0], mouse_pos[1])

                    if self.rotating_start and self.start_config:
                        angle = math.atan2(wy - self.start_config.y, wx - self.start_config.x)
                        self.start_config.theta = angle

                    elif self.rotating_end and self.end_config:
                        angle = math.atan2(wy - self.end_config.y, wx - self.end_config.x)
                        self.end_config.theta = angle

        return True

    def run(self):
        """主循環"""
        clock = pygame.time.Clock()
        running = True

        while running:
            running = self.handle_events()

            # Draw
            self.screen.fill(BLACK)
            self.draw_workspace()
            self.draw_results()
            self.draw_controls()

            # Draw shapes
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


def main():
    """主程式"""
    print("\n" + "="*60)
    print("Interactive Swept Area Testing Tool - Edition 5")
    print("Dynamic Scaling Architecture")
    print("="*60 + "\n")

    model_path = 'best_model_ed5.pth'
    if not os.path.exists(model_path):
        print(f"⚠️  Warning: Model file '{model_path}' not found!")
        print("   The tool will run in GT-only mode.")
        print("   To use the neural network, train the model first.\n")

    tester = InteractiveSweptAreaTester(model_path=model_path, workspace_max=700.0)
    tester.run()


if __name__ == '__main__':
    main()
