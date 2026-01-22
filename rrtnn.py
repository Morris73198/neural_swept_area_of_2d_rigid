"""
2D Rigid Polygon RRT Path Planning with Neural Network Collision Detection

Key Features:
1. Neural Network (Edition 5 U-Net) predicts swept area in ONE forward pass
2. ~2-7x faster than SAT collision detection
3. Dynamic scaling for consistent collision checking
4. Safety margin ONLY during planning (conservative)
5. NO safety margin during execution (precise tracking)
6. Collision detection during execution reports, but DOES NOT stop movement.

Model: best_model_ed5.pth (SimpleUNet, Val IoU: 0.97)
"""

import pygame
import numpy as np
import math
import random
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
from collections import deque
import cv2
import os

# PyTorch for Neural Network
import torch
import torch.nn as nn

# Initialize
pygame.init()

# Constants
WINDOW_WIDTH = 800
WINDOW_HEIGHT = 600
FPS = 60

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (229, 231, 235)
LIGHT_GRAY = (148, 163, 184)
BLUE = (59, 130, 246)
RED = (239, 68, 68)
GREEN = (16, 185, 129)
DARK_BLUE = (30, 58, 138)
YELLOW = (234, 179, 8)
PURPLE = (168, 85, 247)
ORANGE = (251, 146, 60)


@dataclass
class Config:
    """Configuration in C-space (x, y, theta)"""
    x: float
    y: float
    theta: float

    def distance_to(self, other: 'Config') -> float:
        """Calculate distance to another configuration"""
        dx = self.x - other.x
        dy = self.y - other.y
        dtheta = abs(self.theta - other.theta)
        dtheta = min(dtheta, 2 * math.pi - dtheta)
        return math.sqrt(dx**2 + dy**2 + (dtheta * 30)**2)


class MapImage:
    """Image map class for loading external maps"""
    def __init__(self, image_path: str, target_width: int, target_height: int):
        """Load and process image map"""
        self.original = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if self.original is None:
            raise ValueError(f"Cannot read image: {image_path}")

        self.image = cv2.resize(self.original, (target_width, target_height))
        _, self.binary = cv2.threshold(self.image, 128, 255, cv2.THRESH_BINARY)

        rgb_image = cv2.cvtColor(self.image, cv2.COLOR_GRAY2RGB)
        self.surface = pygame.surfarray.make_surface(rgb_image.swapaxes(0, 1))

        self.width = target_width
        self.height = target_height

    def is_occupied(self, x: float, y: float) -> bool:
        """Check if a point is in an obstacle"""
        x_int = int(x)
        y_int = int(y)

        if x_int < 0 or x_int >= self.width or y_int < 0 or y_int >= self.height:
            return True

        return self.binary[y_int, x_int] < 128


class Triangle:
    """Triangle class for decomposed polygons"""
    def __init__(self, v0: Tuple[float, float], v1: Tuple[float, float], v2: Tuple[float, float]):
        self.vertices = [v0, v1, v2]


class PolygonGeometry:
    """Geometry utility class - for polygon operations"""

    @staticmethod
    def compute_area(vertices: List[Tuple[float, float]]) -> float:
        """Compute polygon area (signed, positive=CCW, negative=CW)"""
        n = len(vertices)
        area = 0.0
        for i in range(n):
            j = (i + 1) % n
            area += vertices[i][0] * vertices[j][1]
            area -= vertices[j][0] * vertices[i][1]
        return area / 2.0

    @staticmethod
    def is_ccw(vertices: List[Tuple[float, float]]) -> bool:
        """Check if polygon is counter-clockwise"""
        return PolygonGeometry.compute_area(vertices) > 0

    @staticmethod
    def ensure_ccw(vertices: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """Ensure polygon is counter-clockwise"""
        if not PolygonGeometry.is_ccw(vertices):
            return list(reversed(vertices))
        return vertices

    @staticmethod
    def cross_product_2d(o: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> float:
        """Compute 2D cross product (OA × OB)"""
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    @staticmethod
    def is_convex_vertex(vertices: List[Tuple[float, float]], index: int) -> bool:
        """Check if vertex is convex (in CCW polygon)"""
        n = len(vertices)
        prev_idx = (index - 1) % n
        next_idx = (index + 1) % n

        cross = PolygonGeometry.cross_product_2d(
            vertices[prev_idx],
            vertices[index],
            vertices[next_idx]
        )
        return cross > 0

    @staticmethod
    def point_in_triangle(p: Tuple[float, float],
                          a: Tuple[float, float],
                          b: Tuple[float, float],
                          c: Tuple[float, float]) -> bool:
        """Check if point is in triangle"""
        d1 = PolygonGeometry.cross_product_2d(p, a, b)
        d2 = PolygonGeometry.cross_product_2d(p, b, c)
        d3 = PolygonGeometry.cross_product_2d(p, c, a)

        has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
        has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)

        return not (has_neg and has_pos)

    @staticmethod
    def is_ear(vertices: List[Tuple[float, float]], index: int) -> bool:
        """Improved ear detection"""
        n = len(vertices)

        if not PolygonGeometry.is_convex_vertex(vertices, index):
            return False

        prev_idx = (index - 1) % n
        next_idx = (index + 1) % n

        v_prev = vertices[prev_idx]
        v_curr = vertices[index]
        v_next = vertices[next_idx]

        for i in range(n):
            if i in [prev_idx, index, next_idx]:
                continue

            if PolygonGeometry.point_in_triangle(vertices[i], v_prev, v_curr, v_next):
                return False

        return True


class Polygon:
    """Polygon class - supports concave polygons"""
    def __init__(self, x: float, y: float, theta: float, vertices: List[Tuple[float, float]]):
        self.x = x
        self.y = y
        self.theta = theta
        self.vertices = vertices

        self.vertices = PolygonGeometry.ensure_ccw(self.vertices)
        self.triangles = self._triangulate_improved()

    def _triangulate_improved(self) -> List[Triangle]:
        """Improved ear clipping triangulation algorithm"""
        n = len(self.vertices)

        if n < 3:
            return []

        if n == 3:
            return [Triangle(self.vertices[0], self.vertices[1], self.vertices[2])]

        triangles = []
        vertices = self.vertices.copy()

        max_iterations = n * 2
        iteration = 0

        while len(vertices) > 3 and iteration < max_iterations:
            iteration += 1
            ear_found = False

            for i in range(len(vertices)):
                if PolygonGeometry.is_ear(vertices, i):
                    prev_idx = (i - 1) % len(vertices)
                    next_idx = (i + 1) % len(vertices)

                    triangles.append(Triangle(
                        vertices[prev_idx],
                        vertices[i],
                        vertices[next_idx]
                    ))

                    vertices.pop(i)
                    ear_found = True
                    break

            if not ear_found:
                break

        if len(vertices) == 3:
            triangles.append(Triangle(vertices[0], vertices[1], vertices[2]))
        elif len(vertices) > 3:
            for i in range(1, len(vertices) - 1):
                triangles.append(Triangle(vertices[0], vertices[i], vertices[i + 1]))

        return triangles

    def get_global_vertices(self) -> List[Tuple[float, float]]:
        """Convert to global coordinates"""
        global_vertices = []
        cos_theta = math.cos(self.theta)
        sin_theta = math.sin(self.theta)

        for vx, vy in self.vertices:
            rotated_x = vx * cos_theta - vy * sin_theta
            rotated_y = vx * sin_theta + vy * cos_theta
            global_x = self.x + rotated_x
            global_y = self.y + rotated_y
            global_vertices.append((global_x, global_y))

        return global_vertices

    def get_global_triangles(self) -> List[List[Tuple[float, float]]]:
        """Get triangles in global coordinates"""
        global_triangles = []
        cos_theta = math.cos(self.theta)
        sin_theta = math.sin(self.theta)

        for tri in self.triangles:
            global_tri = []
            for vx, vy in tri.vertices:
                rotated_x = vx * cos_theta - vy * sin_theta
                rotated_y = vx * sin_theta + vy * cos_theta

                global_x = self.x + rotated_x
                global_y = self.y + rotated_y
                global_tri.append((global_x, global_y))
            global_triangles.append(global_tri)

        return global_triangles

    def set_config(self, config: Config):
        """Set configuration"""
        self.x = config.x
        self.y = config.y
        self.theta = config.theta


class DynamicScalingHelper:
    """
    Edition 5: Dynamic Scaling Helper for collision detection
    """

    def __init__(self, image_size: int = 128, target_object_ratio: float = 0.6):
        self.image_size = image_size
        self.target_object_ratio = target_object_ratio
        self.target_size_pixels = int(image_size * target_object_ratio)

    def compute_bounding_box(self, vertices: List[Tuple[float, float]]) -> Dict:
        """Compute bounding box"""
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

    def compute_combined_bbox(self, vertices1: List[Tuple[float, float]],
                              vertices2: List[Tuple[float, float]]) -> Dict:
        """Compute combined bounding box"""
        all_vertices = vertices1 + vertices2
        return self.compute_bounding_box(all_vertices)

    def compute_scale_factor(self, bbox: Dict) -> float:
        """Compute scale factor"""
        actual_size = max(bbox['width'], bbox['height'])
        scale_factor = self.target_size_pixels / (actual_size + 1e-6)
        return scale_factor

    def world_to_pixel(self, x: float, y: float,
                       center_x: float, center_y: float,
                       scale_factor: float) -> Tuple[int, int]:
        """Dynamic coordinate transformation"""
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
        """Convert polygon to mask using dynamic scaling"""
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
        """Scanline polygon fill algorithm - Edition 5 method"""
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


# ============================================================================
# Neural Network Model (SimpleUNet from Edition 5)
# ============================================================================

class SimpleUNet(nn.Module):
    """Edition 5: 簡化的 U-Net for Swept Area Prediction"""

    def __init__(self, in_channels=2):
        super().__init__()

        self.enc1 = self._make_encoder_block(in_channels, 32)
        self.enc2 = self._make_encoder_block(32, 64)
        self.enc3 = self._make_encoder_block(64, 128)
        self.enc4 = self._make_encoder_block(128, 256)

        self.motion_fc = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 256)
        )

        self.bottleneck = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU()
        )

        self.dec4 = self._make_decoder_block(512 + 256, 256)
        self.dec3 = self._make_decoder_block(256 + 128, 128)
        self.dec2 = self._make_decoder_block(128 + 64, 64)
        self.dec1 = self._make_decoder_block(64 + 32, 32)

        self.out_conv = nn.Conv2d(32, 1, 1)
        self.pool = nn.MaxPool2d(2, 2)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

    def _make_encoder_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU()
        )

    def _make_decoder_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU()
        )

    def forward(self, x, motion):
        e1 = self.enc1(x)
        p1 = self.pool(e1)

        e2 = self.enc2(p1)
        p2 = self.pool(e2)

        e3 = self.enc3(p2)
        p3 = self.pool(e3)

        e4 = self.enc4(p3)
        p4 = self.pool(e4)

        motion_emb = self.motion_fc(motion)
        motion_emb = motion_emb.view(-1, 256, 1, 1).expand(-1, -1, 8, 8)

        bottleneck_in = p4 + motion_emb
        b = self.bottleneck(bottleneck_in)

        u4 = self.upsample(b)
        d4 = self.dec4(torch.cat([u4, e4], dim=1))

        u3 = self.upsample(d4)
        d3 = self.dec3(torch.cat([u3, e3], dim=1))

        u2 = self.upsample(d3)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))

        u1 = self.upsample(d2)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))

        output = torch.sigmoid(self.out_conv(d1))
        return output


class CollisionDetectorNN:
    """
    Neural Network Collision Detector
    Uses U-Net to predict swept area in ONE forward pass
    ~2-7x faster than SAT
    """

    def __init__(self, model_path: str, device: str = 'cuda', image_size: int = 128):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.image_size = image_size
        self.scaling_helper = DynamicScalingHelper(image_size=image_size)

        # Load model
        print(f"Loading NN model: {model_path}")
        self.model = SimpleUNet(in_channels=2).to(self.device)

        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        val_iou = checkpoint.get('val_iou', 0)
        print(f"Model loaded (Val IoU: {val_iou:.4f}, Device: {self.device})")

    def _polygon_to_mask(self, vertices: List[Tuple[float, float]],
                         center_x: float, center_y: float,
                         scale_factor: float) -> np.ndarray:
        """Convert polygon to mask"""
        return self.scaling_helper.polygon_to_mask(vertices, center_x, center_y, scale_factor)

    def predict_swept_area(self, robot_vertices: List[Tuple[float, float]],
                          start_config: Config, end_config: Config) -> Tuple[np.ndarray, Dict]:
        """
        Predict swept area using neural network
        Returns: (swept_area_mask, scaling_info)
        """
        polygon = Polygon(0, 0, 0, robot_vertices)

        # Compute bounding box
        polygon.set_config(start_config)
        start_vertices = polygon.get_global_vertices()
        polygon.set_config(end_config)
        end_vertices = polygon.get_global_vertices()

        all_vertices = start_vertices + end_vertices
        xs = [v[0] for v in all_vertices]
        ys = [v[1] for v in all_vertices]

        center_x = (min(xs) + max(xs)) / 2
        center_y = (min(ys) + max(ys)) / 2
        world_size = max(max(xs) - min(xs), max(ys) - min(ys))
        scale_factor = (self.image_size * 0.6) / (world_size + 1e-6)

        # Generate input masks
        start_mask = self._polygon_to_mask(start_vertices, center_x, center_y, scale_factor)
        end_mask = self._polygon_to_mask(end_vertices, center_x, center_y, scale_factor)

        # Compute normalized motion
        dx = (end_config.x - start_config.x) / (world_size + 1e-6)
        dy = (end_config.y - start_config.y) / (world_size + 1e-6)
        dtheta = end_config.theta - start_config.theta
        if dtheta > math.pi:
            dtheta -= 2 * math.pi
        elif dtheta < -math.pi:
            dtheta += 2 * math.pi
        dtheta = dtheta / math.pi

        # Convert to tensor
        input_tensor = torch.stack([
            torch.FloatTensor(start_mask),
            torch.FloatTensor(end_mask)
        ]).unsqueeze(0).to(self.device)

        motion_tensor = torch.FloatTensor([dx, dy, dtheta]).unsqueeze(0).to(self.device)

        # Neural network prediction
        with torch.no_grad():
            swept_area = self.model(input_tensor, motion_tensor)
            swept_area = (swept_area.squeeze().cpu().numpy() > 0.5).astype(np.uint8)

        scaling_info = {
            'center_x': center_x,
            'center_y': center_y,
            'scale_factor': scale_factor,
            'world_size': world_size
        }

        return swept_area, scaling_info

    def check_collision(self, poly1: Polygon, poly2: Polygon, safety_margin: float = 0.0) -> bool:
        """Single point collision check (fallback to rasterization)"""
        vertices1 = poly1.get_global_vertices()
        vertices2 = poly2.get_global_vertices()

        combined_bbox = self.scaling_helper.compute_combined_bbox(vertices1, vertices2)
        scale_factor = self.scaling_helper.compute_scale_factor(combined_bbox)
        center_x = combined_bbox['center_x']
        center_y = combined_bbox['center_y']

        mask1 = self.scaling_helper.polygon_to_mask(vertices1, center_x, center_y, scale_factor)
        mask2 = self.scaling_helper.polygon_to_mask(vertices2, center_x, center_y, scale_factor)

        if safety_margin > 0:
            margin_pixels = int(safety_margin * scale_factor)
            if margin_pixels > 0:
                mask1 = self._binary_dilation(mask1, margin_pixels)

        return np.logical_and(mask1, mask2).any()

    def check_path_collision(self, robot_vertices: List[Tuple[float, float]],
                            start_config: Config, end_config: Config,
                            obstacles: List[Polygon],
                            safety_margin: float = 0.0) -> bool:
        """
        Path collision check using neural network predicted swept area
        ONE forward pass instead of 100+ interpolation steps!
        """
        # Predict swept area
        swept_area, scaling_info = self.predict_swept_area(robot_vertices, start_config, end_config)

        center_x = scaling_info['center_x']
        center_y = scaling_info['center_y']
        scale_factor = scaling_info['scale_factor']

        # Apply safety margin
        if safety_margin > 0:
            margin_pixels = int(safety_margin * scale_factor)
            if margin_pixels > 0:
                swept_area = self._binary_dilation(swept_area, margin_pixels)

        # Check collision with obstacles
        for obs in obstacles:
            obs_vertices = obs.get_global_vertices()
            obs_mask = self._polygon_to_mask(obs_vertices, center_x, center_y, scale_factor)

            if np.logical_and(swept_area, obs_mask).any():
                return True

        return False

    def check_collision_with_image(self, robot: Polygon, map_image,
                                   safety_margin: float = 0.0) -> bool:
        """Collision check with image map (fallback to rasterization)"""
        vertices = robot.get_global_vertices()

        xs = [v[0] for v in vertices]
        ys = [v[1] for v in vertices]

        min_x = max(0, int(min(xs) - safety_margin))
        max_x = min(map_image.width - 1, int(max(xs) + safety_margin))
        min_y = max(0, int(min(ys) - safety_margin))
        max_y = min(map_image.height - 1, int(max(ys) + safety_margin))

        local_width = max_x - min_x + 1
        local_height = max_y - min_y + 1

        if local_width <= 0 or local_height <= 0:
            return True

        robot_mask = np.zeros((local_height, local_width), dtype=np.uint8)
        local_vertices = [(int(x - min_x), int(y - min_y)) for x, y in vertices]
        robot_mask = self._fill_polygon_local(robot_mask, local_vertices)

        if safety_margin > 0:
            margin_pixels = int(safety_margin)
            if margin_pixels > 0:
                robot_mask = self._binary_dilation(robot_mask, margin_pixels)

        for y in range(local_height):
            for x in range(local_width):
                if robot_mask[y, x] > 0:
                    map_x = min_x + x
                    map_y = min_y + y
                    if map_image.is_occupied(map_x, map_y):
                        return True

        return False

    @staticmethod
    def _binary_dilation(mask: np.ndarray, radius: int) -> np.ndarray:
        if radius <= 0:
            return mask
        height, width = mask.shape
        dilated = np.zeros_like(mask, dtype=np.uint8)
        ys, xs = np.where(mask > 0)
        for y, x in zip(ys, xs):
            y_min = max(0, y - radius)
            y_max = min(height, y + radius + 1)
            x_min = max(0, x - radius)
            x_max = min(width, x + radius + 1)
            dilated[y_min:y_max, x_min:x_max] = 1
        return dilated

    def _fill_polygon_local(self, mask: np.ndarray, vertices: List[Tuple[int, int]]) -> np.ndarray:
        if len(vertices) < 3:
            return mask
        height, width = mask.shape
        ys = [v[1] for v in vertices]
        min_y = max(0, min(ys))
        max_y = min(height - 1, max(ys))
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
                x_end = min(width - 1, intersections[i + 1])
                mask[y, x_start:x_end + 1] = 1
        return mask


class CollisionDetectorEd5:
    """
    Edition 5 Collision Detector - Rasterization-based (Fallback)
    Uses polygon-to-mask conversion and mask overlap checking
    """

    def __init__(self, image_size: int = 128):
        self.scaling_helper = DynamicScalingHelper(image_size=image_size)

    @staticmethod
    def binary_dilation(mask: np.ndarray, radius: int) -> np.ndarray:
        """
        Custom binary dilation without scipy dependency

        Args:
            mask: Binary mask (0 or 1)
            radius: Dilation radius in pixels

        Returns:
            Dilated mask
        """
        if radius <= 0:
            return mask

        height, width = mask.shape
        dilated = np.zeros_like(mask, dtype=np.uint8)

        # Find all non-zero pixels
        ys, xs = np.where(mask > 0)

        # For each non-zero pixel, dilate it
        for y, x in zip(ys, xs):
            # Define the dilation window
            y_min = max(0, y - radius)
            y_max = min(height, y + radius + 1)
            x_min = max(0, x - radius)
            x_max = min(width, x + radius + 1)

            # Dilate in a square region (can optimize to circle if needed)
            dilated[y_min:y_max, x_min:x_max] = 1

        return dilated

    def check_collision(self, poly1: Polygon, poly2: Polygon, safety_margin: float = 0.0) -> bool:
        """
        Edition 5 collision detection using rasterization

        Args:
            poly1: First polygon (robot)
            poly2: Second polygon (obstacle)
            safety_margin: Safety margin in pixels (applied to poly1)
        """
        vertices1 = poly1.get_global_vertices()
        vertices2 = poly2.get_global_vertices()

        # Compute combined bounding box
        combined_bbox = self.scaling_helper.compute_combined_bbox(vertices1, vertices2)
        scale_factor = self.scaling_helper.compute_scale_factor(combined_bbox)
        center_x = combined_bbox['center_x']
        center_y = combined_bbox['center_y']

        # Convert polygons to masks
        mask1 = self.scaling_helper.polygon_to_mask(vertices1, center_x, center_y, scale_factor)
        mask2 = self.scaling_helper.polygon_to_mask(vertices2, center_x, center_y, scale_factor)

        # Apply safety margin to mask1 if needed
        if safety_margin > 0:
            margin_pixels = int(safety_margin * scale_factor)
            if margin_pixels > 0:
                mask1 = self.binary_dilation(mask1, margin_pixels)

        # Check overlap
        overlap = np.logical_and(mask1, mask2).any()
        return overlap

    def check_collision_with_image(self, robot: Polygon, map_image: MapImage,
                                   safety_margin: float = 0.0) -> bool:
        """
        Edition 5 collision detection with image map
        Uses rasterization and mask checking
        """
        vertices = robot.get_global_vertices()

        # Compute bounding box for the robot
        xs = [v[0] for v in vertices]
        ys = [v[1] for v in vertices]

        min_x = max(0, int(min(xs) - safety_margin))
        max_x = min(map_image.width - 1, int(max(xs) + safety_margin))
        min_y = max(0, int(min(ys) - safety_margin))
        max_y = min(map_image.height - 1, int(max(ys) + safety_margin))

        # Create a local mask for the robot
        local_width = max_x - min_x + 1
        local_height = max_y - min_y + 1

        if local_width <= 0 or local_height <= 0:
            return True  # Out of bounds

        # Rasterize robot polygon in local coordinates
        robot_mask = np.zeros((local_height, local_width), dtype=np.uint8)

        # Convert vertices to local coordinates
        local_vertices = [(int(x - min_x), int(y - min_y)) for x, y in vertices]

        # Use scanline fill
        robot_mask = self._fill_polygon_local(robot_mask, local_vertices)

        # Apply safety margin if needed
        if safety_margin > 0:
            margin_pixels = int(safety_margin)
            if margin_pixels > 0:
                robot_mask = self.binary_dilation(robot_mask, margin_pixels)

        # Check collision with map
        for y in range(local_height):
            for x in range(local_width):
                if robot_mask[y, x] > 0:
                    map_x = min_x + x
                    map_y = min_y + y
                    if map_image.is_occupied(map_x, map_y):
                        return True

        return False

    def _fill_polygon_local(self, mask: np.ndarray, vertices: List[Tuple[int, int]]) -> np.ndarray:
        """Scanline polygon fill for local mask"""
        if len(vertices) < 3:
            return mask

        height, width = mask.shape

        ys = [v[1] for v in vertices]
        min_y = max(0, min(ys))
        max_y = min(height - 1, max(ys))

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
                x_end = min(width - 1, intersections[i + 1])
                mask[y, x_start:x_end + 1] = 1

        return mask


class ConcavePolygonDecomposer:
    """Concave polygon decomposer - utility for complex image polygons"""

    @staticmethod
    def is_simple_enough(vertices: List[Tuple[float, float]], max_vertices: int = 12) -> bool:
        return len(vertices) <= max_vertices

    @staticmethod
    def decompose_complex_polygon(vertices: List[Tuple[float, float]]) -> List[List[Tuple[float, float]]]:
        """Decompose a complex (many-vertex) concave polygon into simpler ones"""
        if ConcavePolygonDecomposer.is_simple_enough(vertices):
            return [vertices]

        n = len(vertices)
        best_split = None
        max_dist = 0

        for i in range(n):
            for j in range(i + 2, n):
                if j == (i + n - 1) % n:
                    continue

                dx = vertices[j][0] - vertices[i][0]
                dy = vertices[j][1] - vertices[i][1]
                dist = math.sqrt(dx**2 + dy**2)

                if ConcavePolygonDecomposer._is_valid_diagonal(vertices, i, j):
                    if dist > max_dist:
                        max_dist = dist
                        best_split = (i, j)

        if best_split is None:
            return [vertices]

        i, j = best_split

        poly1 = vertices[i:j+1]
        poly2 = vertices[j:] + vertices[:i+1]

        result = []
        result.extend(ConcavePolygonDecomposer.decompose_complex_polygon(poly1))
        result.extend(ConcavePolygonDecomposer.decompose_complex_polygon(poly2))

        return result

    @staticmethod
    def _is_valid_diagonal(vertices: List[Tuple[float, float]], i: int, j: int) -> bool:
        """Check if diagonal (i, j) is inside and does not intersect edges"""
        n = len(vertices)
        p1, p2 = vertices[i], vertices[j]

        for k in range(n):
            if k in [i, j, (i-1)%n, (i+1)%n, (j-1)%n, (j+1)%n]:
                continue

            next_k = (k + 1) % n
            p3, p4 = vertices[k], vertices[next_k]

            if ConcavePolygonDecomposer._segments_intersect(p1, p2, p3, p4):
                return False

        return True

    @staticmethod
    def _segments_intersect(p1: Tuple[float, float], p2: Tuple[float, float],
                            p3: Tuple[float, float], p4: Tuple[float, float]) -> bool:
        """Check if two line segments intersect"""
        def ccw(A, B, C):
            return (C[1]-A[1]) * (B[0]-A[0]) > (B[1]-A[1]) * (C[0]-A[0])

        return ccw(p1,p3,p4) != ccw(p2,p3,p4) and ccw(p1,p2,p3) != ccw(p1,p2,p4)


class PathPlanner:
    """Path planning utility"""

    @staticmethod
    def interpolate_path(config0: Config, config1: Config, steps: int) -> List[Config]:
        """Path interpolation"""
        path = []
        for i in range(steps + 1):
            t = i / steps

            dtheta = config1.theta - config0.theta
            if dtheta > math.pi:
                dtheta -= 2 * math.pi
            elif dtheta < -math.pi:
                dtheta += 2 * math.pi

            config = Config(
                x=config0.x + t * (config1.x - config0.x),
                y=config0.y + t * (config1.y - config0.y),
                theta=config0.theta + t * dtheta
            )
            path.append(config)
        return path

    @staticmethod
    def compute_swept_volume_points(robot_vertices: List[Tuple[float, float]],
                                    path: List[Config],
                                    steps_per_segment: int = 5) -> List[Tuple[float, float]]:
        """Compute swept volume (list of all points the robot occupies)"""
        all_points = []

        for i in range(len(path) - 1):
            interpolated = PathPlanner.interpolate_path(path[i], path[i+1], steps_per_segment)

            for config in interpolated:
                robot = Polygon(config.x, config.y, config.theta, robot_vertices)
                vertices = robot.get_global_vertices()
                all_points.extend(vertices)

        if path:
            robot = Polygon(path[-1].x, path[-1].y, path[-1].theta, robot_vertices)
            vertices = robot.get_global_vertices()
            all_points.extend(vertices)

        return all_points


class RRTNode:
    """RRT node"""
    def __init__(self, config: Config, parent: Optional['RRTNode'] = None):
        self.config = config
        self.parent = parent
        self.children = []

    def add_child(self, child: 'RRTNode'):
        self.children.append(child)


class RRTPlanner:
    """RRT path planner - uses Neural Network collision detection (~2-7x faster than SAT)"""

    def __init__(self, robot_vertices: List[Tuple[float, float]],
                 obstacles: List[Polygon],
                 workspace_bounds: Tuple[float, float, float, float],
                 collision_detector,  # CollisionDetectorNN instance
                 max_iterations: int = 1000,
                 step_size: float = 30.0,
                 goal_sample_rate: float = 0.1,
                 planning_safety_margin: float = 6.0):
        self.robot_vertices = robot_vertices
        self.obstacles = obstacles
        self.workspace_bounds = workspace_bounds
        self.max_iterations = max_iterations
        self.step_size = step_size
        self.goal_sample_rate = goal_sample_rate
        self.planning_safety_margin = planning_safety_margin

        # Neural Network collision detector (passed in)
        self.collision_detector = collision_detector

        self.nodes = []
        self.path = []

    def sample_config(self, goal_config: Config) -> Config:
        """Sample a random configuration"""
        if random.random() < self.goal_sample_rate:
            return Config(goal_config.x, goal_config.y, goal_config.theta)

        x = random.uniform(self.workspace_bounds[0], self.workspace_bounds[1])
        y = random.uniform(self.workspace_bounds[2], self.workspace_bounds[3])
        theta = random.uniform(-math.pi, math.pi)

        return Config(x, y, theta)

    def nearest_node(self, config: Config) -> RRTNode:
        """Find the nearest node in the RRT tree"""
        min_dist = float('inf')
        nearest = self.nodes[0]

        for node in self.nodes:
            dist = node.config.distance_to(config)
            if dist < min_dist:
                min_dist = dist
                nearest = node

        return nearest

    def steer(self, from_config: Config, to_config: Config) -> Config:
        """Steer from one config towards another"""
        dist = from_config.distance_to(to_config)

        if dist <= self.step_size:
            return to_config

        ratio = self.step_size / dist
        new_x = from_config.x + ratio * (to_config.x - from_config.x)
        new_y = from_config.y + ratio * (to_config.y - from_config.y)

        dtheta = to_config.theta - from_config.theta
        if dtheta > math.pi:
            dtheta -= 2 * math.pi
        elif dtheta < -math.pi:
            dtheta += 2 * math.pi

        new_theta = from_config.theta + ratio * dtheta
        new_theta = math.atan2(math.sin(new_theta), math.cos(new_theta))

        return Config(new_x, new_y, new_theta)

    def is_collision_free(self, config: Config) -> bool:
        """Check collision with planning safety margin (Edition 5 method)"""
        robot = Polygon(config.x, config.y, config.theta, self.robot_vertices)

        # Check workspace bounds
        vertices = robot.get_global_vertices()
        for vx, vy in vertices:
            if (vx < self.workspace_bounds[0] or vx > self.workspace_bounds[1] or
                vy < self.workspace_bounds[2] or vy > self.workspace_bounds[3]):
                return False

        # Check against polygon obstacles (with margin) using Edition 5 method
        for obs in self.obstacles:
            if self.collision_detector.check_collision(robot, obs, self.planning_safety_margin):
                return False

        return True

    def is_path_collision_free(self, from_config: Config, to_config: Config, steps: int = 100) -> bool:
        """
        Check path collision using Neural Network predicted swept area
        ONE forward pass instead of 100+ interpolation steps!
        """
        # Use neural network to predict swept area and check collision
        has_collision = self.collision_detector.check_path_collision(
            self.robot_vertices,
            from_config,
            to_config,
            self.obstacles,
            safety_margin=self.planning_safety_margin
        )
        return not has_collision

    def find_nearest_valid_config(self, initial_config: Config, max_attempts: int = 1000, max_radius: float = 150.0) -> Optional[Config]:
        """Find nearest collision-free configuration"""
        if self.is_collision_free(initial_config):
            return initial_config

        print(f"Initial config in collision. Searching for nearby safe start point...")

        best_config = None
        min_dist = float('inf')

        for i in range(1, max_attempts + 1):
            radius = random.uniform(0, max_radius)
            angle = random.uniform(0, 2 * math.pi)

            new_x = initial_config.x + radius * math.cos(angle)
            new_y = initial_config.y + radius * math.sin(angle)
            new_theta = initial_config.theta

            candidate_config = Config(new_x, new_y, new_theta)

            if self.is_collision_free(candidate_config):
                dist = initial_config.distance_to(candidate_config)
                if dist < min_dist:
                    min_dist = dist
                    best_config = candidate_config

                    if dist < 10.0:
                        print(f"Found nearby safe start point after {i} attempts (dist: {dist:.1f})")
                        return best_config

        if best_config:
            print(f"Found nearest safe start point after {max_attempts} attempts (dist: {min_dist:.1f})")
        else:
            print(f"Failed to find a safe start point within {max_radius} radius.")

        return best_config

    def plan(self, start_config: Config, goal_config: Config, callback=None) -> List[Config]:
        """Plan path with Edition 5 collision detection and safety margin"""
        adjusted_start_config = self.find_nearest_valid_config(start_config)

        if adjusted_start_config is None:
            print("Start configuration in collision and no nearby safe point found!")
            return []

        start_config = adjusted_start_config

        if not self.is_collision_free(goal_config):
            print("Goal configuration in collision!")
            return []

        self.nodes = [RRTNode(start_config)]
        self.path = []

        for i in range(self.max_iterations):
            if callback and i % 10 == 0:
                callback(i, self.max_iterations)

            rand_config = self.sample_config(goal_config)
            nearest = self.nearest_node(rand_config)
            new_config = self.steer(nearest.config, rand_config)

            if self.is_path_collision_free(nearest.config, new_config, steps=100):
                new_node = RRTNode(new_config, nearest)
                nearest.add_child(new_node)
                self.nodes.append(new_node)

                if new_config.distance_to(goal_config) < self.step_size:
                    if self.is_path_collision_free(new_config, goal_config, steps=100):
                        goal_node = RRTNode(goal_config, new_node)
                        new_node.add_child(goal_node)
                        self.nodes.append(goal_node)

                        self.path = self.extract_path(goal_node)
                        print(f"Path found! Iterations: {i+1}")
                        return self.path

        print("Failed to find path within iteration limit")
        return []

    def extract_path(self, goal_node: RRTNode) -> List[Config]:
        """Extract the path from the goal node to the root"""
        path = []
        node = goal_node

        while node is not None:
            path.append(node.config)
            node = node.parent

        path.reverse()
        return path


class Simulator:
    """Main simulator - Neural Network collision detection (~2-7x faster than SAT)"""

    # Model path (can be overridden)
    MODEL_PATH = "best_model_ed5.pth"

    def __init__(self):
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("RRT - Neural Network Collision Detection (U-Net)")
        self.clock = pygame.time.Clock()

        # Planning safety margin (used ONLY during RRT planning)
        self.planning_safety_margin = 6.0

        # Neural Network collision detector
        model_path = self.MODEL_PATH
        if not os.path.exists(model_path):
            # Try alternative paths
            alt_paths = [
                "best_model_ed5.pth",
                "/home/morris/neural_swept_area_of_2d_rigid/best_model_ed5.pth",
                "models_ed5/best_model_ed5.pth"
            ]
            for p in alt_paths:
                if os.path.exists(p):
                    model_path = p
                    break

        print(f"\n{'='*60}")
        print("Initializing Neural Network Collision Detector")
        print(f"{'='*60}")
        self.collision_detector = CollisionDetectorNN(model_path=model_path, image_size=128)
        print(f"{'='*60}\n")

        # Robot shapes
        self.robot_shapes = {
            'rectangle': [(-20, -15), (20, -15), (20, 15), (-20, 15)],
            'triangle': [(70, 0), (-20, 15), (-20, -15)],
            'L-shape': [(-30, -20), (30, -20), (30, -5), (15, -5), (15, 20), (-30, 20)]
        }

        self.current_shape = 'triangle'

        # Robot configuration
        self.current_config = Config(100, 100, 0)
        self.target_config = Config(700, 500, math.pi / 2)
        self.robot = Polygon(self.current_config.x, self.current_config.y,
                             self.current_config.theta, self.robot_shapes[self.current_shape])

        # Maps
        self.maps = {
            'narrow_passage': self.create_narrow_passage_map(),
            'maze': self.create_maze_map(),
            'simple': self.create_simple_map(),
            's_curve': self.create_s_curve_map()
        }
        self.current_map = 'narrow_passage'
        self.obstacles = self.maps[self.current_map]

        # Image map
        self.map_image: Optional[MapImage] = None
        self.use_image_map = False
        self.decompose_complex_polygons = True

        # RRT
        self.rrt_iterations = 1000
        self.rrt_planner: Optional[RRTPlanner] = None
        self.planned_path: List[Config] = []
        self.executing_path = False
        self.path_index = 0
        self.planning_status = f"Press P | NN Plan:{self.planning_safety_margin:.1f}px Exec:0px"
        self.swept_volume_points = []
        self.path_execution_time = 0
        self.max_execution_time = 1000

        # State
        self.running = True
        self.velocity = {'vx': 0, 'vy': 0, 'omega': 0}
        self.is_moving = False
        self.collision_detected = False
        self.show_swept_volume = True

        # Font
        self.font = pygame.font.Font(None, 24)
        self.small_font = pygame.font.Font(None, 18)

        self.update_collisions()

    def create_narrow_passage_map(self) -> List[Polygon]:
        return [
            Polygon(150, 100, 0, [(-100, -20), (100, -20), (100, 20), (-100, 20)]),
            Polygon(350, 100, 0, [(-100, -20), (100, -20), (100, 20), (-100, 20)]),
            Polygon(550, 100, 0, [(-100, -20), (100, -20), (100, 20), (-100, 20)]),
            Polygon(150, 500, 0, [(-100, -20), (100, -20), (100, 20), (-100, 20)]),
            Polygon(350, 500, 0, [(-100, -20), (100, -20), (100, 20), (-100, 20)]),
            Polygon(550, 500, 0, [(-100, -20), (100, -20), (100, 20), (-100, 20)]),
            Polygon(250, 250, 0, [(-15, -80), (15, -80), (15, 80), (-15, 80)]),
            Polygon(450, 350, 0, [(-15, -80), (15, -80), (15, 80), (-15, 80)]),
            Polygon(350, 180, 0, [(-30, -25), (30, -25), (30, 25), (-30, 25)]),
            Polygon(550, 420, 0, [(-30, -25), (30, -25), (30, 25), (-30, 25)]),
        ]

    def create_maze_map(self) -> List[Polygon]:
        return [
            Polygon(200, 200, 0, [(-20, -150), (20, -150), (20, 150), (-20, 150)]),
            Polygon(400, 350, 0, [(-20, -200), (20, -200), (20, 200), (-20, 200)]),
            Polygon(600, 250, 0, [(-20, -150), (20, -150), (20, 150), (-20, 150)]),
            Polygon(300, 150, 0, [(-80, -20), (80, -20), (80, 20), (-80, 20)]),
            Polygon(500, 450, 0, [(-80, -20), (80, -20), (80, 20), (-80, 20)]),
        ]

    def create_simple_map(self) -> List[Polygon]:
        return [
            Polygon(300, 200, 0, [(-30, -30), (30, -30), (30, 30), (-30, 30)]),
            Polygon(500, 300, 0, [(-25, -40), (25, -40), (0, 40)]),
            Polygon(400, 450, 0, [(-35, -25), (35, -25), (35, 25), (-35, 25)])
        ]

    def create_s_curve_map(self) -> List[Polygon]:
        return [
            Polygon(200, 150, 0, [(-150, -20), (150, -20), (150, 20), (-150, 20)]),
            Polygon(600, 450, 0, [(-150, -20), (150, -20), (150, 20), (-150, 20)]),
            Polygon(300, 250, 0, [(-80, -20), (80, -20), (80, 20), (-80, 20)]),
            Polygon(500, 350, 0, [(-80, -20), (80, -20), (80, 20), (-80, 20)]),
            Polygon(400, 300, 0, [(-80, -20), (80, -20), (80, 20), (-80, 20)]),
            Polygon(100, 300, 0, [(-20, -150), (20, -150), (20, 150), (-20, 150)]),
            Polygon(700, 300, 0, [(-20, -150), (20, -150), (20, 150), (-20, 150)]),
        ]

    def convert_image_to_polygons(self, epsilon_factor: float = 0.003) -> List[Polygon]:
        """Convert image to concave polygons"""
        if not self.use_image_map or self.map_image is None:
            return []

        print(f"\n===== Converting PNG to polygons =====")

        inverted_binary = 255 - self.map_image.binary
        contours, _ = cv2.findContours(
            inverted_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        polygon_obstacles = []

        for idx, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if area < 50:
                continue

            perimeter = cv2.arcLength(contour, True)
            epsilon = epsilon_factor * perimeter
            approx = cv2.approxPolyDP(contour, epsilon, True)

            if len(approx) < 3:
                continue

            vertices_list = [(float(p[0][0]), float(p[0][1])) for p in approx]

            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = M["m10"] / M["m00"]
                cy = M["m01"] / M["m00"]
            else:
                x, y, w, h = cv2.boundingRect(contour)
                cx, cy = x + w / 2, y + h / 2

            relative_vertices = [(v[0] - cx, v[1] - cy) for v in vertices_list]

            if self.decompose_complex_polygons and len(relative_vertices) > 12:
                sub_polygons = ConcavePolygonDecomposer.decompose_complex_polygon(relative_vertices)

                for sub_vertices in sub_polygons:
                    sub_cx = sum(v[0] for v in sub_vertices) / len(sub_vertices)
                    sub_cy = sum(v[1] for v in sub_vertices) / len(sub_vertices)

                    adjusted_vertices = [(v[0] - sub_cx, v[1] - sub_cy) for v in sub_vertices]

                    polygon_obstacles.append(
                        Polygon(x=cx + sub_cx, y=cy + sub_cy, theta=0.0,
                               vertices=adjusted_vertices)
                    )
            else:
                polygon_obstacles.append(
                    Polygon(x=cx, y=cy, theta=0.0, vertices=relative_vertices)
                )

        print(f"Total {len(polygon_obstacles)} polygons")
        print("=====================================\n")

        return polygon_obstacles

    def load_image_map(self, image_path: str):
        """Load image map"""
        try:
            self.map_image = MapImage(image_path, WINDOW_WIDTH, WINDOW_HEIGHT)
            self.use_image_map = True
            self.obstacles = []
            self.planned_path = []
            self.swept_volume_points = []
            self.planning_status = f"Image loaded | NN Plan:{self.planning_safety_margin:.1f}px Exec:0px. Press P"
            print(f"Image map loaded: {image_path}")
        except Exception as e:
            self.planning_status = f"Load failed: {str(e)}"
            print(f"Load error: {e}")

    def switch_map(self, map_name: str):
        """Switch built-in map"""
        if map_name in self.maps:
            self.current_map = map_name
            self.obstacles = self.maps[map_name]
            self.use_image_map = False
            self.map_image = None
            self.planned_path = []
            self.swept_volume_points = []
            self.planning_status = f"Map: {map_name} | NN Plan:{self.planning_safety_margin:.1f}px Exec:0px"
            self.update_collisions()
            print(f"Switched to {map_name}")

    def update_collisions(self):
        """Update collision detection WITHOUT safety margin (Edition 5 method)"""
        self.robot.set_config(self.current_config)
        self.collision_detected = False

        if self.use_image_map and self.map_image is not None:
            if self.collision_detector.check_collision_with_image(self.robot, self.map_image, 0.0):
                self.collision_detected = True
                return

        for obs in self.obstacles:
            if self.collision_detector.check_collision(self.robot, obs, 0.0):
                self.collision_detected = True
                break

    def plan_path_rrt(self):
        """RRT path planning WITH Neural Network collision detection"""
        self.planning_status = f"Planning... ({self.rrt_iterations} iters)"
        print(f"\n{self.planning_status} [Neural Network with margin: {self.planning_safety_margin:.1f}px]")

        planner_obstacles = self.obstacles.copy()

        if self.use_image_map and self.map_image is not None:
            converted_polygons = self.convert_image_to_polygons(epsilon_factor=0.003)
            planner_obstacles = converted_polygons
            self.planning_status = f"Planning with {len(converted_polygons)} polygons..."

        try:
            self.rrt_planner = RRTPlanner(
                robot_vertices=self.robot.vertices,
                obstacles=planner_obstacles,
                workspace_bounds=(0, WINDOW_WIDTH, 0, WINDOW_HEIGHT),
                collision_detector=self.collision_detector,  # Pass NN detector
                max_iterations=self.rrt_iterations,
                step_size=35.0,
                goal_sample_rate=0.2,
                planning_safety_margin=self.planning_safety_margin
            )

            def update_callback(iteration, max_iter):
                self.planning_status = f"Planning... {iteration}/{max_iter}"
                self.render()
                pygame.event.pump()

            self.planned_path = self.rrt_planner.plan(
                self.current_config,
                self.target_config,
                callback=update_callback
            )

            if self.planned_path and self.planned_path[0].distance_to(self.current_config) > 1e-3:
                new_start = self.planned_path[0]
                print(f"Start moved to safe point: ({new_start.x:.0f}, {new_start.y:.0f})")
                self.current_config = new_start
                self.robot.set_config(self.current_config)
                self.update_collisions()

            if self.planned_path:
                self.swept_volume_points = PathPlanner.compute_swept_volume_points(
                    self.robot.vertices,
                    self.planned_path,
                    steps_per_segment=5
                )

                self.planning_status = f"✓ Path found! {len(self.planned_path)} waypoints | NN Plan:{self.planning_safety_margin:.1f}px Exec:0px"
                print(self.planning_status)
            else:
                self.swept_volume_points = []
                self.planning_status = "✗ No path found. Try increasing iterations (+)"
                print(self.planning_status)
        except Exception as e:
            self.swept_volume_points = []
            self.planning_status = f"✗ Error: {str(e)}"
            print(self.planning_status)
            import traceback
            traceback.print_exc()

    def execute_path(self):
        """Execute path"""
        if self.planned_path:
            self.executing_path = True
            self.path_index = 0
            self.path_execution_time = 0
            self.planning_status = "Executing path... [NN, NO margin] (Collisions report only)"
            print("\n" + self.planning_status)
        else:
            self.planning_status = "✗ No path! Press P to plan first"

    def update_path_execution(self):
        """Path execution WITHOUT safety margin (Edition 5 precise tracking)"""
        if not self.executing_path or not self.planned_path:
            return

        self.path_execution_time += 1
        max_total_time = self.max_execution_time * len(self.planned_path) / 10

        if self.path_execution_time > max_total_time:
            self.executing_path = False
            self.planning_status = "⚠ Timeout! Press P to replan"
            print("Execution timeout!")
            return

        if self.path_index >= len(self.planned_path):
            self.executing_path = False
            self.planning_status = "✓ Execution complete!"
            print("Execution complete!")
            return

        target = self.planned_path[self.path_index]
        dist = self.current_config.distance_to(target)

        arrival_threshold = 5.0 if self.path_index == len(self.planned_path) - 1 else 3.0

        if dist < arrival_threshold:
            self.path_index += 1
            if self.path_index >= len(self.planned_path):
                self.current_config = target
                self.executing_path = False
                self.planning_status = "✓ Execution complete!"
            return

        base_speed = 2.0
        speed = min(base_speed, dist / 5.0)
        speed = max(speed, 0.5)

        dx = target.x - self.current_config.x
        dy = target.y - self.current_config.y
        length = math.sqrt(dx**2 + dy**2)

        if length > 0:
            actual_move_distance = min(speed, length)
            move_dx = dx / length * actual_move_distance
            move_dy = dy / length * actual_move_distance
        else:
            move_dx = 0
            move_dy = 0

        dtheta = target.theta - self.current_config.theta
        if dtheta > math.pi:
            dtheta -= 2 * math.pi
        elif dtheta < -math.pi:
            dtheta += 2 * math.pi

        rotation_speed = 0.05

        new_theta = self.current_config.theta + dtheta * rotation_speed

        self.current_config = Config(
            self.current_config.x + move_dx,
            self.current_config.y + move_dy,
            new_theta
        )

        self.current_config.theta = math.atan2(
            math.sin(self.current_config.theta),
            math.cos(self.current_config.theta)
        )

        self.robot.set_config(self.current_config)
        self.update_collisions()

        if self.collision_detected:
            self.planning_status = "🚨 Collision! Execution Continuing... (NN)"
            print(f"🚨 Actual collision at ({self.current_config.x:.0f}, {self.current_config.y:.0f}). Continuing execution.")

    def handle_events(self):
        """Event handling"""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False

            elif event.type == pygame.KEYDOWN:
                speed = 2
                rot_speed = 0.05

                if event.key == pygame.K_UP and not (event.mod & pygame.KMOD_SHIFT):
                    self.executing_path = False
                    self.velocity['vx'] = speed * math.cos(self.current_config.theta)
                    self.velocity['vy'] = speed * math.sin(self.current_config.theta)
                    self.is_moving = True

                elif event.key == pygame.K_DOWN and not (event.mod & pygame.KMOD_SHIFT):
                    self.executing_path = False
                    self.velocity['vx'] = -speed * math.cos(self.current_config.theta)
                    self.velocity['vy'] = -speed * math.sin(self.current_config.theta)
                    self.is_moving = True

                elif event.key == pygame.K_LEFT:
                    self.executing_path = False
                    self.velocity['omega'] = -rot_speed
                    self.is_moving = True

                elif event.key == pygame.K_RIGHT:
                    self.executing_path = False
                    self.velocity['omega'] = rot_speed
                    self.is_moving = True

                elif event.key == pygame.K_SPACE:
                    self.is_moving = False
                    self.executing_path = False
                    self.velocity = {'vx': 0, 'vy': 0, 'omega': 0}

                elif event.key == pygame.K_r:
                    self.reset()

                elif event.key == pygame.K_s:
                    self.show_swept_volume = not self.show_swept_volume
                    status = "ON" if self.show_swept_volume else "OFF"
                    print(f"Swept volume: {status}")

                elif event.key == pygame.K_p:
                    self.plan_path_rrt()

                elif event.key == pygame.K_g:
                    self.execute_path()

                elif event.key == pygame.K_t:
                    self.toggle_robot_shape()

                elif event.key == pygame.K_l:
                    default_map = "map.png"
                    if os.path.exists(default_map):
                        self.load_image_map(default_map)
                    else:
                        self.planning_status = "map.png not found"

                elif event.key == pygame.K_d:
                    self.decompose_complex_polygons = not self.decompose_complex_polygons
                    mode = "decompose" if self.decompose_complex_polygons else "preserve"
                    self.planning_status = f"Mode: {mode} | NN Plan:{self.planning_safety_margin:.1f}px"
                    print(f"Polygon mode: {mode}")

                elif event.key == pygame.K_m:
                    if not self.use_image_map:
                        map_names = list(self.maps.keys())
                        current_index = map_names.index(self.current_map)
                        next_index = (current_index + 1) % len(map_names)
                        self.switch_map(map_names[next_index])

                elif event.key == pygame.K_PLUS or event.key == pygame.K_EQUALS:
                    self.rrt_iterations = min(5000, self.rrt_iterations + 100)
                    self.planning_status = f"RRT: {self.rrt_iterations}"

                elif event.key == pygame.K_MINUS:
                    self.rrt_iterations = max(100, self.rrt_iterations - 100)
                    self.planning_status = f"RRT: {self.rrt_iterations}"

                elif event.key == pygame.K_UP and (event.mod & pygame.KMOD_SHIFT):
                    self.planning_safety_margin += 1.0
                    self.planning_status = f"Planning margin: {self.planning_safety_margin:.1f}px"
                    print(f"Planning safety margin: {self.planning_safety_margin:.1f}px")

                elif event.key == pygame.K_DOWN and (event.mod & pygame.KMOD_SHIFT):
                    self.planning_safety_margin = max(0.0, self.planning_safety_margin - 1.0)
                    self.planning_status = f"Planning margin: {self.planning_safety_margin:.1f}px"
                    print(f"Planning safety margin: {self.planning_safety_margin:.1f}px")

    def toggle_robot_shape(self):
        """Toggle robot shape"""
        shapes = ['triangle', 'rectangle', 'L-shape']
        current_idx = shapes.index(self.current_shape)
        next_idx = (current_idx + 1) % len(shapes)

        new_shape_name = shapes[next_idx]
        self.current_shape = new_shape_name

        self.robot = Polygon(
            self.current_config.x,
            self.current_config.y,
            self.current_config.theta,
            self.robot_shapes[new_shape_name]
        )

        self.planned_path = []
        self.swept_volume_points = []
        self.planning_status = f"Shape: {self.current_shape}. Press P to replan"
        self.update_collisions()

    def update(self):
        """Update physics"""
        if self.executing_path:
            self.update_path_execution()
        elif self.is_moving:
            new_x = self.current_config.x + self.velocity['vx']
            new_y = self.current_config.y + self.velocity['vy']
            new_theta = self.current_config.theta + self.velocity['omega']

            if 0 <= new_x <= WINDOW_WIDTH and 0 <= new_y <= WINDOW_HEIGHT:
                self.current_config = Config(new_x, new_y, new_theta)
                self.current_config.theta = math.atan2(math.sin(new_theta), math.cos(new_theta))
            else:
                self.is_moving = False

            self.robot.set_config(self.current_config)
            self.update_collisions()

            if self.collision_detected and self.is_moving:
                self.is_moving = False
                self.velocity = {'vx': 0, 'vy': 0, 'omega': 0}

    def draw_grid(self):
        """Draw a light grid"""
        GRID_SIZE = 50
        for x in range(0, WINDOW_WIDTH, GRID_SIZE):
            pygame.draw.line(self.screen, GRAY, (x, 0), (x, WINDOW_HEIGHT))
        for y in range(0, WINDOW_HEIGHT, GRID_SIZE):
            pygame.draw.line(self.screen, GRAY, (0, y), (WINDOW_WIDTH, y))

    def draw_swept_volume(self):
        """Draw swept volume"""
        if not self.show_swept_volume or not self.swept_volume_points:
            return

        s = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
        for point in self.swept_volume_points:
            pygame.draw.circle(s, (59, 130, 246, 50), (int(point[0]), int(point[1])), 2)
        self.screen.blit(s, (0, 0))

    def draw_rrt_tree(self):
        """Draw RRT tree"""
        if not self.rrt_planner or not self.rrt_planner.nodes:
            return

        for node in self.rrt_planner.nodes:
            if node.parent:
                pygame.draw.line(
                    self.screen,
                    LIGHT_GRAY,
                    (int(node.parent.config.x), int(node.parent.config.y)),
                    (int(node.config.x), int(node.config.y)),
                    1
                )

        for node in self.rrt_planner.nodes:
            pygame.draw.circle(
                self.screen,
                LIGHT_GRAY,
                (int(node.config.x), int(node.config.y)),
                2
            )

    def draw_path(self):
        """Draw planned path"""
        if not self.planned_path or len(self.planned_path) < 2:
            return

        for i in range(len(self.planned_path) - 1):
            pygame.draw.line(
                self.screen,
                PURPLE,
                (int(self.planned_path[i].x), int(self.planned_path[i].y)),
                (int(self.planned_path[i+1].x), int(self.planned_path[i+1].y)),
                3
            )

        for config in self.planned_path:
            pygame.draw.circle(
                self.screen,
                ORANGE,
                (int(config.x), int(config.y)),
                4
            )

    def draw_axis(self, x: float, y: float, theta: float, scale=30):
        """Draw robot's local coordinate system"""
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)

        end_x = x + scale * cos_t
        end_y = y + scale * sin_t
        pygame.draw.line(self.screen, RED, (x, y), (end_x, end_y), 2)

        end_x = x + scale * math.cos(theta + math.pi / 2)
        end_y = y + scale * math.sin(theta + math.pi / 2)
        pygame.draw.line(self.screen, GREEN, (x, y), (end_x, end_y), 2)

        pygame.draw.circle(self.screen, DARK_BLUE, (int(x), int(y)), 3)

    def draw_info(self):
        """Draw status information"""
        y_offset = 10

        map_name = "Image Map" if self.use_image_map else self.current_map.replace('_', ' ').title()
        text = self.font.render(f"Map: {map_name} (Neural Network)", True, DARK_BLUE)
        self.screen.blit(text, (10, y_offset))
        y_offset += 25

        text = self.small_font.render(
            f"Current: ({self.current_config.x:.0f}, {self.current_config.y:.0f}, "
            f"{math.degrees(self.current_config.theta):.0f}°) [{self.current_shape}]",
            True, BLACK
        )
        self.screen.blit(text, (10, y_offset))
        y_offset += 20

        text = self.small_font.render(
            f"Target: ({self.target_config.x:.0f}, {self.target_config.y:.0f}, "
            f"{math.degrees(self.target_config.theta):.0f}°)",
            True, BLACK
        )
        self.screen.blit(text, (10, y_offset))
        y_offset += 20

        collision_text = "Yes🛑" if self.collision_detected else "No✅"
        text = self.small_font.render(f"Collision: {collision_text}", True, RED if self.collision_detected else GREEN)
        self.screen.blit(text, (10, y_offset))
        y_offset += 20

        status_color = GREEN if "✓" in self.planning_status else (
            RED if "✗" in self.planning_status or "🚨" in self.planning_status else (
                ORANGE if "⚠" in self.planning_status else BLACK
            )
        )
        text = self.small_font.render(self.planning_status, True, status_color)
        self.screen.blit(text, (10, y_offset))
        y_offset += 20

        if self.executing_path and self.planned_path:
            progress = (self.path_index / len(self.planned_path)) * 100
            text = self.small_font.render(
                f"Executing: {self.path_index}/{len(self.planned_path)} ({progress:.1f}%)",
                True, PURPLE
            )
            self.screen.blit(text, (10, y_offset))

        controls = [
            "P=Plan | G=Execute | R=Reset | L=PNG | M=NextMap | D=ToggleMode",
            "Arrows=Move | Space=Stop | T=Shape | S=SweptVolume",
            f"RRT:{self.rrt_iterations}(+/-) | NN PlanMargin:{self.planning_safety_margin:.1f}px(Shift+↑↓) ExecMargin:0px"
        ]

        y_offset = WINDOW_HEIGHT - 75
        for line in controls:
            text = self.small_font.render(line, True, BLACK)
            self.screen.blit(text, (10, y_offset))
            y_offset += 20

    def render(self):
        """Render scene"""
        self.screen.fill(WHITE)

        if self.use_image_map and self.map_image is not None:
            self.screen.blit(self.map_image.surface, (0, 0))
        else:
            self.draw_grid()

        if self.rrt_planner and self.rrt_planner.nodes:
            self.draw_rrt_tree()

        self.draw_swept_volume()
        self.draw_path()

        temp_robot = Polygon(
            self.target_config.x, self.target_config.y,
            self.target_config.theta, self.robot.vertices
        )
        target_vertices = temp_robot.get_global_vertices()
        s = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
        pygame.draw.polygon(s, (16, 185, 129, 100), target_vertices)
        self.screen.blit(s, (0, 0))
        pygame.draw.polygon(self.screen, GREEN, target_vertices, 2)
        self.draw_axis(self.target_config.x, self.target_config.y,
                       self.target_config.theta, 25)

        if not self.use_image_map or (self.rrt_planner and self.rrt_planner.obstacles):
            obs_list = self.rrt_planner.obstacles if self.rrt_planner and self.use_image_map else self.obstacles

            for obs in obs_list:
                vertices = obs.get_global_vertices()
                pygame.draw.polygon(self.screen, (100, 116, 139), vertices)
                pygame.draw.polygon(self.screen, (51, 65, 85), vertices, 1)

        robot_vertices = self.robot.get_global_vertices()
        color = RED if self.collision_detected else BLUE
        pygame.draw.polygon(self.screen, color, robot_vertices, 3)
        self.draw_axis(self.current_config.x, self.current_config.y,
                       self.current_config.theta)

        self.draw_info()
        pygame.display.flip()

    def reset(self):
        """Reset simulation"""
        self.current_config = Config(100, 100, 0)
        self.robot.set_config(self.current_config)
        self.velocity = {'vx': 0, 'vy': 0, 'omega': 0}
        self.is_moving = False
        self.executing_path = False
        self.planned_path = []
        self.swept_volume_points = []
        self.path_execution_time = 0
        self.planning_status = f"Press P | NN Plan:{self.planning_safety_margin:.1f}px Exec:0px"

        if self.use_image_map and self.map_image is not None:
            self.obstacles = []
        else:
            self.obstacles = self.maps[self.current_map]

        self.update_collisions()

    def run(self):
        """Main loop"""
        while self.running:
            self.handle_events()
            self.update()
            self.render()
            self.clock.tick(FPS)

        pygame.quit()


if __name__ == "__main__":
    print("""
    ===== RRT Path Planning: Neural Network Collision Detection =====

    ✨ Neural Network Features:
    1. U-Net predicts swept area in ONE forward pass
    2. ~2-7x faster than SAT collision detection
    3. Model: best_model_ed5.pth (Val IoU: 0.97)
    4. Dynamic scaling for consistent checking

    Strategy:
    1. PLANNING: NN predicts swept area + safety margin (conservative, safer paths)
    2. EXECUTION: Rasterization NO safety margin (precise tracking). Collisions ignored.

    🎮 Controls:
    P: Plan path (WITH margin)
    G: Execute path (NO margin)
    R: Reset
    M: Next map
    L: Load 'map.png'
    T: Toggle shape
    S: Swept volume
    +/-: RRT iterations
    Shift+↑↓: Adjust PLANNING margin
    Arrows: Manual control (stops on collision)
    Space: Stop
    ================================================================
    """)

    try:
        import cv2
        print("✅ OpenCV installed")
    except ImportError:
        print("⚠️  Warning: OpenCV not installed (required for image maps)")

    try:
        import torch
        if torch.cuda.is_available():
            print(f"✅ PyTorch with CUDA: {torch.cuda.get_device_name(0)}\n")
        else:
            print("⚠️  PyTorch CPU only (GPU recommended)\n")
    except ImportError:
        print("❌ PyTorch not installed!\n")

    simulator = Simulator()
    simulator.run()