"""
RRT Batch Testing Program with Neural Network Collision Detection
Based on rrtnn.py (Edition 7 U-Net)

Features:
1. Neural Network (U-Net) predicts swept area in ONE forward pass
2. ~2-7x faster than SAT collision detection
3. PNG map only (no preset maps)
4. Configurable test iterations
5. Statistics: success rate, planning time, path length, NN predictions
6. Optional visualization (plot=True/False)

Model: best_model_ed7.pth (SimpleUNetEd7, Val IoU: 0.97)
"""

import numpy as np
import math
import random
import time
import cv2
import os
from typing import List, Tuple, Optional
from dataclasses import dataclass
import json
from datetime import datetime

# PyTorch for Neural Network
import torch
import torch.nn as nn

# Pygame import (optional for visualization)
try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False
    print("Warning: pygame not available. Visualization disabled.")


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

        self.width = target_width
        self.height = target_height

        # Create pygame surface if available
        if PYGAME_AVAILABLE:
            rgb_image = cv2.cvtColor(self.image, cv2.COLOR_GRAY2RGB)
            self.surface = pygame.surfarray.make_surface(rgb_image.swapaxes(0, 1))
        else:
            self.surface = None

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
    """Geometry utility class"""

    @staticmethod
    def compute_area(vertices: List[Tuple[float, float]]) -> float:
        """Compute polygon area"""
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
        """Compute 2D cross product"""
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    @staticmethod
    def is_convex_vertex(vertices: List[Tuple[float, float]], index: int) -> bool:
        """Check if vertex is convex"""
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


class ConcavePolygonDecomposer:
    """Concave polygon decomposer"""

    @staticmethod
    def is_simple_enough(vertices: List[Tuple[float, float]], max_vertices: int = 12) -> bool:
        return len(vertices) <= max_vertices

    @staticmethod
    def decompose_complex_polygon(vertices: List[Tuple[float, float]]) -> List[List[Tuple[float, float]]]:
        """Decompose a complex concave polygon into simpler ones"""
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
        """Check if diagonal is valid"""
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


# ============================================================================
# Neural Network Model and Collision Detector (Edition 7)
# ============================================================================

class DynamicScalingHelper:
    """Edition 7: Dynamic Scaling Helper for collision detection"""

    def __init__(self, image_size: int = 128, target_object_ratio: float = 0.6):
        self.image_size = image_size
        self.target_object_ratio = target_object_ratio
        self.target_size_pixels = int(image_size * target_object_ratio)

    def compute_bounding_box(self, vertices: List[Tuple[float, float]]) -> dict:
        """Compute bounding box"""
        xs = [v[0] for v in vertices]
        ys = [v[1] for v in vertices]

        return {
            'min_x': min(xs), 'max_x': max(xs),
            'min_y': min(ys), 'max_y': max(ys),
            'width': max(xs) - min(xs), 'height': max(ys) - min(ys),
            'center_x': (min(xs) + max(xs)) / 2,
            'center_y': (min(ys) + max(ys)) / 2
        }

    def compute_combined_bbox(self, vertices1: List[Tuple[float, float]],
                              vertices2: List[Tuple[float, float]]) -> dict:
        """Compute combined bounding box"""
        all_vertices = vertices1 + vertices2
        return self.compute_bounding_box(all_vertices)

    def compute_scale_factor(self, bbox: dict) -> float:
        """Compute scale factor"""
        actual_size = max(bbox['width'], bbox['height'])
        return self.target_size_pixels / (actual_size + 1e-6)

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
        """Convert polygon to mask using OpenCV fillPoly (much faster)"""
        mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)

        if len(vertices) < 3:
            return mask

        # Convert to pixel coordinates
        pixel_vertices = np.array([
            self.world_to_pixel(x, y, center_x, center_y, scale_factor)
            for x, y in vertices
        ], dtype=np.int32)

        # Use OpenCV fillPoly - much faster than Python scanline
        cv2.fillPoly(mask, [pixel_vertices], 1)
        return mask


class SimpleUNetEd7(nn.Module):
    """Edition 7: U-Net with Early Motion Fusion for Swept Area Prediction"""

    def __init__(self, in_channels=2):
        super().__init__()

        # Early Motion Fusion: first encoder takes in_channels + 3 (motion channels)
        self.enc1 = self._make_encoder_block(in_channels + 3, 32)
        self.enc2 = self._make_encoder_block(32, 64)
        self.enc3 = self._make_encoder_block(64, 128)
        self.enc4 = self._make_encoder_block(128, 256)

        self.bottleneck = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU()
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
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU()
        )

    def _make_decoder_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU()
        )

    def forward(self, x, motion):
        # Early Motion Fusion: broadcast motion to spatial dims and concat with input
        b, _, h, w = x.shape
        motion_map = motion.view(b, 3, 1, 1).expand(b, 3, h, w)
        x = torch.cat([x, motion_map], dim=1)  # [B, in_channels+3, H, W]

        e1 = self.enc1(x)
        p1 = self.pool(e1)
        e2 = self.enc2(p1)
        p2 = self.pool(e2)
        e3 = self.enc3(p2)
        p3 = self.pool(e3)
        e4 = self.enc4(p3)
        p4 = self.pool(e4)

        b_out = self.bottleneck(p4)

        u4 = self.upsample(b_out)
        d4 = self.dec4(torch.cat([u4, e4], dim=1))
        u3 = self.upsample(d4)
        d3 = self.dec3(torch.cat([u3, e3], dim=1))
        u2 = self.upsample(d3)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = self.upsample(d2)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))

        return torch.sigmoid(self.out_conv(d1))


class CollisionDetectorNN:
    """Neural Network Collision Detector - Edition 7 U-Net (Optimized)"""

    def __init__(self, model_path: str, device: str = 'cuda', image_size: int = 128, use_fp16: bool = True):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.image_size = image_size
        self.use_fp16 = use_fp16 and torch.cuda.is_available()
        self.scaling_helper = DynamicScalingHelper(image_size=image_size)

        # Load model
        print(f"Loading NN model: {model_path}")
        self.model = SimpleUNetEd7(in_channels=2).to(self.device)

        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        # FP16 optimization for faster inference on GPU
        if self.use_fp16:
            self.model = self.model.half()
            print("FP16 mode enabled for faster inference")

        # JIT compile for additional speedup
        try:
            dummy_input = torch.zeros(1, 2, image_size, image_size, device=self.device)
            dummy_motion = torch.zeros(1, 3, device=self.device)
            if self.use_fp16:
                dummy_input = dummy_input.half()
                dummy_motion = dummy_motion.half()
            self.model = torch.jit.trace(self.model, (dummy_input, dummy_motion))
            print("JIT compilation enabled")
        except Exception as e:
            print(f"JIT compilation failed, using eager mode: {e}")

        val_iou = checkpoint.get('val_iou', 0)
        print(f"Model loaded (Val IoU: {val_iou:.4f}, Device: {self.device})")

        # Statistics counters
        self.nn_prediction_count = 0
        self.point_collision_count = 0

    def reset_counters(self):
        """Reset statistics counters"""
        self.nn_prediction_count = 0
        self.point_collision_count = 0

    def _polygon_to_mask(self, vertices: List[Tuple[float, float]],
                         center_x: float, center_y: float,
                         scale_factor: float) -> np.ndarray:
        """Convert polygon to mask"""
        return self.scaling_helper.polygon_to_mask(vertices, center_x, center_y, scale_factor)

    def predict_swept_area(self, robot_vertices: List[Tuple[float, float]],
                           start_config: Config, end_config: Config) -> Tuple[np.ndarray, dict]:
        """Predict swept area using neural network (optimized)"""
        self.nn_prediction_count += 1

        # Reuse polygon object if possible
        if not hasattr(self, '_cached_polygon') or self._cached_vertices != robot_vertices:
            self._cached_polygon = Polygon(0, 0, 0, robot_vertices)
            self._cached_vertices = robot_vertices

        polygon = self._cached_polygon

        polygon.set_config(start_config)
        start_vertices = polygon.get_global_vertices()
        polygon.set_config(end_config)
        end_vertices = polygon.get_global_vertices()

        # Fast bounding box calculation
        all_xs = [v[0] for v in start_vertices] + [v[0] for v in end_vertices]
        all_ys = [v[1] for v in start_vertices] + [v[1] for v in end_vertices]

        min_x, max_x = min(all_xs), max(all_xs)
        min_y, max_y = min(all_ys), max(all_ys)

        center_x = (min_x + max_x) / 2
        center_y = (min_y + max_y) / 2
        world_size = max(max_x - min_x, max_y - min_y)
        scale_factor = (self.image_size * 0.6) / (world_size + 1e-6)

        start_mask = self._polygon_to_mask(start_vertices, center_x, center_y, scale_factor)
        end_mask = self._polygon_to_mask(end_vertices, center_x, center_y, scale_factor)

        # Normalized motion
        dx = (end_config.x - start_config.x) / (world_size + 1e-6)
        dy = (end_config.y - start_config.y) / (world_size + 1e-6)
        dtheta = end_config.theta - start_config.theta
        if dtheta > math.pi:
            dtheta -= 2 * math.pi
        elif dtheta < -math.pi:
            dtheta += 2 * math.pi
        dtheta = dtheta / math.pi

        # Optimized tensor creation - use pre-allocated buffers with FP16 support
        if not hasattr(self, '_input_buffer'):
            dtype = torch.float16 if self.use_fp16 else torch.float32
            self._input_buffer = torch.zeros(1, 2, self.image_size, self.image_size,
                                             dtype=dtype, device=self.device)
            self._motion_buffer = torch.zeros(1, 3, dtype=dtype, device=self.device)
            # Pre-allocate CPU staging buffers
            self._cpu_mask_buffer = np.zeros((2, self.image_size, self.image_size), dtype=np.float32)

        # Fill CPU buffer first (faster than individual copies)
        self._cpu_mask_buffer[0] = start_mask.astype(np.float32)
        self._cpu_mask_buffer[1] = end_mask.astype(np.float32)

        # Single copy to GPU
        self._input_buffer.copy_(torch.from_numpy(self._cpu_mask_buffer).unsqueeze(0), non_blocking=True)
        self._motion_buffer[0, 0] = dx
        self._motion_buffer[0, 1] = dy
        self._motion_buffer[0, 2] = dtheta

        with torch.no_grad():
            output = self.model(self._input_buffer, self._motion_buffer)
            swept_area = (output.squeeze().cpu().numpy() > 0.5).astype(np.uint8)

        scaling_info = {
            'center_x': center_x, 'center_y': center_y,
            'scale_factor': scale_factor, 'world_size': world_size
        }

        return swept_area, scaling_info

    def check_collision(self, poly1: Polygon, poly2: Polygon, safety_margin: float = 0.0) -> bool:
        """Single point collision check using rasterization"""
        self.point_collision_count += 1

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
                             safety_margin: float = 0.0,
                             map_image: 'MapImage' = None) -> bool:
        """Path collision check using neural network predicted swept area"""
        swept_area, scaling_info = self.predict_swept_area(robot_vertices, start_config, end_config)

        center_x = scaling_info['center_x']
        center_y = scaling_info['center_y']
        scale_factor = scaling_info['scale_factor']

        if safety_margin > 0:
            margin_pixels = int(safety_margin * scale_factor)
            if margin_pixels > 0:
                swept_area = self._binary_dilation(swept_area, margin_pixels)

        # Fast path: use map image directly if available
        if map_image is not None:
            return self._check_swept_area_with_map(swept_area, scaling_info, map_image)

        # Fallback: check against polygon obstacles
        for obs in obstacles:
            obs_vertices = obs.get_global_vertices()
            obs_mask = self._polygon_to_mask(obs_vertices, center_x, center_y, scale_factor)

            if np.logical_and(swept_area, obs_mask).any():
                return True

        return False

    def _check_swept_area_with_map(self, swept_area: np.ndarray, scaling_info: dict,
                                    map_image: 'MapImage') -> bool:
        """Check swept area collision directly with map image (vectorized for speed)"""
        center_x = scaling_info['center_x']
        center_y = scaling_info['center_y']
        scale_factor = scaling_info['scale_factor']

        # Get swept area pixel coordinates
        ys, xs = np.where(swept_area > 0)
        if len(xs) == 0:
            return False

        # Vectorized conversion to world coordinates
        dx_scaled = xs - self.image_size / 2
        dy_scaled = self.image_size / 2 - ys

        world_xs = (center_x + dx_scaled / scale_factor).astype(np.int32)
        world_ys = (center_y + dy_scaled / scale_factor).astype(np.int32)

        # Clip to map bounds
        world_xs = np.clip(world_xs, 0, map_image.width - 1)
        world_ys = np.clip(world_ys, 0, map_image.height - 1)

        # Vectorized collision check using map binary image
        # map_image.binary: white (255) = free, black (0) = obstacle
        collision_values = map_image.binary[world_ys, world_xs]

        # Return True if any pixel is in obstacle (value < 128)
        return np.any(collision_values < 128)

    @staticmethod
    def _binary_dilation(mask: np.ndarray, radius: int) -> np.ndarray:
        """Binary dilation using OpenCV (much faster than pure Python)"""
        if radius <= 0:
            return mask
        # Use OpenCV's dilate - much faster than Python loops
        kernel_size = 2 * radius + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        dilated = cv2.dilate(mask, kernel, iterations=1)
        return dilated


# ============================================================================
# RRT Planner with Neural Network Collision Detection
# ============================================================================

class RRTNode:
    """RRT node"""
    def __init__(self, config: Config, parent: Optional['RRTNode'] = None):
        self.config = config
        self.parent = parent
        self.children = []

    def add_child(self, child: 'RRTNode'):
        self.children.append(child)


class RRTPlannerNN:
    """RRT path planner using Neural Network collision detection"""

    def __init__(self, robot_vertices: List[Tuple[float, float]],
                 obstacles: List[Polygon],
                 workspace_bounds: Tuple[float, float, float, float],
                 collision_detector: CollisionDetectorNN,
                 max_iterations: int = 1000,
                 step_size: float = 30.0,
                 goal_sample_rate: float = 0.1,
                 planning_safety_margin: float = 6.0,
                 map_image: 'MapImage' = None):
        self.robot_vertices = robot_vertices
        self.obstacles = obstacles
        self.workspace_bounds = workspace_bounds
        self.collision_detector = collision_detector
        self.max_iterations = max_iterations
        self.step_size = step_size
        self.goal_sample_rate = goal_sample_rate
        self.planning_safety_margin = planning_safety_margin
        self.map_image = map_image  # For fast collision checking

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
        """Check collision with planning safety margin"""
        robot = Polygon(config.x, config.y, config.theta, self.robot_vertices)

        vertices = robot.get_global_vertices()
        for vx, vy in vertices:
            if (vx < self.workspace_bounds[0] or vx > self.workspace_bounds[1] or
                vy < self.workspace_bounds[2] or vy > self.workspace_bounds[3]):
                return False

        # Use map image for fast collision check if available
        if self.map_image is not None:
            margin_int = int(self.planning_safety_margin)
            for vx, vy in vertices:
                for dx in range(-margin_int, margin_int + 1, 2):  # Sample every 2 pixels
                    for dy in range(-margin_int, margin_int + 1, 2):
                        if self.map_image.is_occupied(vx + dx, vy + dy):
                            return False
            return True

        # Fallback: check against polygon obstacles
        for obs in self.obstacles:
            if self.collision_detector.check_collision(robot, obs, self.planning_safety_margin):
                return False

        return True

    def is_path_collision_free(self, from_config: Config, to_config: Config, steps: int = 100) -> bool:
        """Check path collision using Neural Network predicted swept area"""
        has_collision = self.collision_detector.check_path_collision(
            self.robot_vertices,
            from_config,
            to_config,
            self.obstacles,
            safety_margin=self.planning_safety_margin,
            map_image=self.map_image  # Pass map_image for faster checking
        )
        return not has_collision

    def find_nearest_valid_config(self, initial_config: Config, max_attempts: int = 1000, max_radius: float = 150.0) -> Optional[Config]:
        """Find nearest collision-free configuration"""
        if self.is_collision_free(initial_config):
            return initial_config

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
                        return best_config

        return best_config

    def plan(self, start_config: Config, goal_config: Config) -> Tuple[List[Config], int]:
        """Plan path with NN collision detection. Returns (path, iterations_used)"""
        adjusted_start_config = self.find_nearest_valid_config(start_config)

        if adjusted_start_config is None:
            return [], 0

        start_config = adjusted_start_config

        if not self.is_collision_free(goal_config):
            return [], 0

        self.nodes = [RRTNode(start_config)]
        self.path = []

        for i in range(self.max_iterations):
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
                        return self.path, i + 1

        return [], self.max_iterations

    def extract_path(self, goal_node: RRTNode) -> List[Config]:
        """Extract the path from the goal node to the root"""
        path = []
        node = goal_node

        while node is not None:
            path.append(node.config)
            node = node.parent

        path.reverse()
        return path


# ============================================================================
# Helper Functions
# ============================================================================

def convert_image_to_polygons(map_image: MapImage, epsilon_factor: float = 0.003) -> List[Polygon]:
    """Convert image to concave polygons"""
    inverted_binary = 255 - map_image.binary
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

        if len(relative_vertices) > 12:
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

    return polygon_obstacles


def calculate_path_length(path: List[Config]) -> float:
    """Calculate total path length"""
    if len(path) < 2:
        return 0.0

    total_length = 0.0
    for i in range(len(path) - 1):
        dx = path[i+1].x - path[i].x
        dy = path[i+1].y - path[i].y
        total_length += math.sqrt(dx**2 + dy**2)

    return total_length


# ============================================================================
# Visualizer
# ============================================================================

class Visualizer:
    """Visualization class for RRT planning"""

    def __init__(self, width: int, height: int, map_image: MapImage):
        if not PYGAME_AVAILABLE:
            raise RuntimeError("Pygame not available for visualization")

        pygame.init()
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("RRT-NN Batch Test - Neural Network Collision Detection")
        self.map_image = map_image
        self.font = pygame.font.Font(None, 24)
        self.small_font = pygame.font.Font(None, 18)

        # Colors
        self.WHITE = (255, 255, 255)
        self.BLACK = (0, 0, 0)
        self.GRAY = (229, 231, 235)
        self.LIGHT_GRAY = (148, 163, 184)
        self.BLUE = (59, 130, 246)
        self.RED = (239, 68, 68)
        self.GREEN = (16, 185, 129)
        self.DARK_BLUE = (30, 58, 138)
        self.PURPLE = (168, 85, 247)
        self.ORANGE = (251, 146, 60)
        self.CYAN = (6, 182, 212)

    def draw_rrt_tree(self, planner: RRTPlannerNN):
        """Draw RRT tree"""
        if not planner.nodes:
            return

        for node in planner.nodes:
            if node.parent:
                pygame.draw.line(
                    self.screen,
                    self.LIGHT_GRAY,
                    (int(node.parent.config.x), int(node.parent.config.y)),
                    (int(node.config.x), int(node.config.y)),
                    1
                )

        for node in planner.nodes:
            pygame.draw.circle(
                self.screen,
                self.LIGHT_GRAY,
                (int(node.config.x), int(node.config.y)),
                2
            )

    def draw_path(self, path: List[Config]):
        """Draw the path"""
        if len(path) < 2:
            return

        for i in range(len(path) - 1):
            pygame.draw.line(
                self.screen,
                self.CYAN,
                (int(path[i].x), int(path[i].y)),
                (int(path[i+1].x), int(path[i+1].y)),
                3
            )

        for config in path:
            pygame.draw.circle(
                self.screen,
                self.ORANGE,
                (int(config.x), int(config.y)),
                4
            )

    def draw_robot(self, config: Config, vertices: List[Tuple[float, float]], color):
        """Draw robot at given configuration"""
        robot = Polygon(config.x, config.y, config.theta, vertices)
        robot_vertices = robot.get_global_vertices()
        pygame.draw.polygon(self.screen, color, robot_vertices, 2)
        pygame.draw.circle(self.screen, color, (int(config.x), int(config.y)), 3)

    def render(self, test_num: int, num_tests: int, planner: RRTPlannerNN,
               path: List[Config], start_config: Config, goal_config: Config,
               robot_vertices: List[Tuple[float, float]], status: str,
               nn_predictions: int):
        """Render the current state"""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False

        self.screen.fill(self.WHITE)

        if self.map_image.surface:
            self.screen.blit(self.map_image.surface, (0, 0))

        self.draw_rrt_tree(planner)
        self.draw_path(path)

        self.draw_robot(start_config, robot_vertices, self.BLUE)
        self.draw_robot(goal_config, robot_vertices, self.GREEN)

        y_offset = 10
        text = self.font.render(f"Test {test_num}/{num_tests} (Neural Network)", True, self.DARK_BLUE)
        self.screen.blit(text, (10, y_offset))
        y_offset += 25

        text = self.small_font.render(status, True, self.BLACK)
        self.screen.blit(text, (10, y_offset))
        y_offset += 20

        text = self.small_font.render(f"NN Predictions: {nn_predictions}", True, self.CYAN)
        self.screen.blit(text, (10, y_offset))

        pygame.display.flip()
        return True

    def close(self):
        """Close pygame"""
        pygame.quit()


# ============================================================================
# Main Batch Test Function
# ============================================================================

def run_batch_test(map_path: str,
                   model_path: str = "best_model_ed7.pth",
                   num_tests: int = 1000,
                   start_config: Config = None,
                   goal_config: Config = None,
                   robot_shape: str = 'triangle',
                   max_iterations: int = 5000,
                   planning_safety_margin: float = 6.0,
                   workspace_width: int = 800,
                   workspace_height: int = 600,
                   plot: bool = True,
                   seed: int = 42):
    """
    Run batch tests for RRT planning with Neural Network collision detection

    Args:
        map_path: Path to PNG map file
        model_path: Path to NN model file (best_model_ed7.pth)
        num_tests: Number of test iterations
        start_config: Start configuration (default: (100, 100, 0))
        goal_config: Goal configuration (default: (700, 500, pi/2))
        robot_shape: Robot shape ('triangle', 'rectangle', 'L-shape')
        max_iterations: Max RRT iterations per test
        planning_safety_margin: Safety margin for planning
        workspace_width: Workspace width
        workspace_height: Workspace height
        plot: Enable visualization (default: True)
    """

    # Robot shapes
    robot_shapes = {
        'rectangle': [(-20, -15), (20, -15), (20, 15), (-20, 15)],
        'triangle': [(70, 0), (-20, 15), (-20, -15)],
        'L-shape': [(-30, -20), (30, -20), (30, -5), (15, -5), (15, 20), (-30, 20)]
    }

    if robot_shape not in robot_shapes:
        raise ValueError(f"Unknown robot shape: {robot_shape}")

    robot_vertices = robot_shapes[robot_shape]

    # Default configurations
    if start_config is None:
        start_config = Config(100, 100, 0)
    if goal_config is None:
        goal_config = Config(700, 500, math.pi / 2)

    print("=" * 80)
    print("RRT BATCH TEST - NEURAL NETWORK COLLISION DETECTION")
    print("=" * 80)
    print(f"Map: {map_path}")
    print(f"Model: {model_path}")
    print(f"Number of tests: {num_tests}")
    print(f"Robot shape: {robot_shape}")
    print(f"Start: ({start_config.x:.0f}, {start_config.y:.0f}, {math.degrees(start_config.theta):.0f} deg)")
    print(f"Goal: ({goal_config.x:.0f}, {goal_config.y:.0f}, {math.degrees(goal_config.theta):.0f} deg)")
    print(f"Max iterations per test: {max_iterations}")
    print(f"Planning safety margin: {planning_safety_margin}px")
    print(f"Visualization: {'Enabled' if plot else 'Disabled'}")
    print(f"Seed: {seed}")
    print("=" * 80)

    # Find model path
    if not os.path.exists(model_path):
        alt_paths = [
            "best_model_ed7.pth",
            "/home/morris/neural_swept_area_of_2d_rigid/best_model_ed7.pth",
            "models_ed7/best_model_ed7.pth"
        ]
        for p in alt_paths:
            if os.path.exists(p):
                model_path = p
                break

    # Initialize Neural Network collision detector
    print("\nInitializing Neural Network collision detector...")
    try:
        collision_detector = CollisionDetectorNN(model_path=model_path, image_size=128)
        print("NN collision detector initialized")
    except Exception as e:
        print(f"Failed to initialize NN collision detector: {e}")
        return

    # Load map
    print("\nLoading map...")
    try:
        map_image = MapImage(map_path, workspace_width, workspace_height)
        print("Map loaded successfully")
    except Exception as e:
        print(f"Failed to load map: {e}")
        return

    # Convert to polygons
    print("\nConverting map to polygons...")
    obstacles = convert_image_to_polygons(map_image, epsilon_factor=0.003)
    print(f"Converted to {len(obstacles)} polygons")

    # Initialize visualizer if plot is enabled
    visualizer = None
    if plot:
        if not PYGAME_AVAILABLE:
            print("Warning: Pygame not available. Visualization disabled.")
            plot = False
        else:
            try:
                visualizer = Visualizer(workspace_width, workspace_height, map_image)
                print("Visualization enabled")
            except Exception as e:
                print(f"Warning: Failed to initialize visualizer: {e}")
                plot = False

    # Test results storage
    results = {
        'success_count': 0,
        'fail_count': 0,
        'planning_times': [],
        'path_lengths': [],
        'iterations_used': [],
        'nn_predictions': [],
        'test_details': []
    }

    # Run tests
    print("\n" + "=" * 80)
    print("RUNNING TESTS")
    print("=" * 80)

    for test_num in range(1, num_tests + 1):
        random.seed(seed + test_num)
        np.random.seed(seed + test_num)

        print(f"\nTest {test_num}/{num_tests}...", end=" ")

        # Reset collision detector counters
        collision_detector.reset_counters()

        # Create planner
        planner = RRTPlannerNN(
            robot_vertices=robot_vertices,
            obstacles=obstacles,
            workspace_bounds=(0, workspace_width, 0, workspace_height),
            collision_detector=collision_detector,
            max_iterations=max_iterations,
            step_size=35.0,
            goal_sample_rate=0.2,
            planning_safety_margin=planning_safety_margin,
            map_image=map_image  # Pass map for fast collision checking
        )

        # Measure planning time
        start_time = time.time()
        path, iterations = planner.plan(start_config, goal_config)
        planning_time = time.time() - start_time

        # Get NN prediction count
        nn_predictions = collision_detector.nn_prediction_count

        # Calculate path length
        path_length = calculate_path_length(path)

        # Record results
        success = len(path) > 0

        test_detail = {
            'test_number': test_num,
            'success': success,
            'planning_time': planning_time,
            'path_length': path_length,
            'iterations_used': iterations,
            'num_waypoints': len(path),
            'nn_predictions': nn_predictions
        }

        results['test_details'].append(test_detail)

        if success:
            results['success_count'] += 1
            results['planning_times'].append(planning_time)
            results['path_lengths'].append(path_length)
            results['iterations_used'].append(iterations)
            results['nn_predictions'].append(nn_predictions)
            print(f"SUCCESS | Time: {planning_time:.3f}s | Length: {path_length:.1f} | Iters: {iterations} | NN: {nn_predictions}")
        else:
            results['fail_count'] += 1
            results['nn_predictions'].append(nn_predictions)
            print(f"FAILED | Time: {planning_time:.3f}s | Iters: {iterations} | NN: {nn_predictions}")

        # Visualize if enabled
        if plot and visualizer:
            status = f"{'SUCCESS' if success else 'FAILED'} | Time: {planning_time:.3f}s | Length: {path_length:.1f} | Iters: {iterations}"
            continue_running = visualizer.render(
                test_num, num_tests, planner, path,
                start_config, goal_config, robot_vertices, status,
                nn_predictions
            )
            if not continue_running:
                print("\nUser closed visualization window. Stopping tests.")
                break
            time.sleep(0.5)

    # Calculate statistics
    print("\n" + "=" * 80)
    print("STATISTICS")
    print("=" * 80)

    total_tests = results['success_count'] + results['fail_count']
    success_rate = (results['success_count'] / total_tests) * 100 if total_tests > 0 else 0
    print(f"\nSuccess Rate: {success_rate:.2f}% ({results['success_count']}/{total_tests})")
    print(f"Failed: {results['fail_count']}/{total_tests}")

    if results['planning_times']:
        avg_time = np.mean(results['planning_times'])
        std_time = np.std(results['planning_times'])
        min_time = np.min(results['planning_times'])
        max_time = np.max(results['planning_times'])

        print(f"\nPlanning Time (successful tests only):")
        print(f"  Average: {avg_time:.3f}s")
        print(f"  Std Dev: {std_time:.3f}s")
        print(f"  Min: {min_time:.3f}s")
        print(f"  Max: {max_time:.3f}s")

    if results['path_lengths']:
        avg_length = np.mean(results['path_lengths'])
        std_length = np.std(results['path_lengths'])
        min_length = np.min(results['path_lengths'])
        max_length = np.max(results['path_lengths'])

        print(f"\nPath Length (successful tests only):")
        print(f"  Average: {avg_length:.1f} pixels")
        print(f"  Std Dev: {std_length:.1f} pixels")
        print(f"  Min: {min_length:.1f} pixels")
        print(f"  Max: {max_length:.1f} pixels")

    if results['iterations_used']:
        avg_iters = np.mean(results['iterations_used'])
        print(f"\nAverage Iterations (successful): {avg_iters:.1f}")

    if results['nn_predictions']:
        avg_nn = np.mean(results['nn_predictions'])
        print(f"\nNN Predictions (all tests):")
        print(f"  Average: {avg_nn:.1f}")
        print(f"  Total: {sum(results['nn_predictions'])}")

    # Save results to JSON
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"rrtnn_test_results_{timestamp}.json"

    output_data = {
        'test_config': {
            'map_path': map_path,
            'model_path': model_path,
            'num_tests': num_tests,
            'robot_shape': robot_shape,
            'start_config': {'x': start_config.x, 'y': start_config.y, 'theta': start_config.theta},
            'goal_config': {'x': goal_config.x, 'y': goal_config.y, 'theta': goal_config.theta},
            'max_iterations': max_iterations,
            'planning_safety_margin': planning_safety_margin,
            'workspace_width': workspace_width,
            'workspace_height': workspace_height,
            'collision_detection': 'Neural Network (Edition 7 U-Net)'
        },
        'summary': {
            'success_rate': success_rate,
            'success_count': results['success_count'],
            'fail_count': results['fail_count'],
            'avg_planning_time': float(np.mean(results['planning_times'])) if results['planning_times'] else 0,
            'avg_path_length': float(np.mean(results['path_lengths'])) if results['path_lengths'] else 0,
            'avg_iterations': float(np.mean(results['iterations_used'])) if results['iterations_used'] else 0,
            'avg_nn_predictions': float(np.mean(results['nn_predictions'])) if results['nn_predictions'] else 0,
            'total_nn_predictions': sum(results['nn_predictions'])
        },
        'test_details': results['test_details']
    }

    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"\nResults saved to: {output_file}")
    print("=" * 80)

    # Close visualizer if it was initialized
    if visualizer:
        visualizer.close()


if __name__ == "__main__":
    import sys

    # Default parameters
    map_path = "mapd.png"
    model_path = "best_model_ed7.pth"
    num_tests = 1000
    plot = True

    # Parse command line arguments
    if len(sys.argv) > 1:
        map_path = sys.argv[1]
    if len(sys.argv) > 2:
        num_tests = int(sys.argv[2])
    if len(sys.argv) > 3:
        plot = sys.argv[3].lower() in ['true', '1', 'yes', 'y']
    if len(sys.argv) > 4:
        model_path = sys.argv[4]

    print(f"""
Usage: python rrtnn_batch_test.py [map_path] [num_tests] [plot] [model_path]
  map_path:   PNG map file path (default: mapd.png)
  num_tests:  Number of test iterations (default: 100)
  plot:       Enable visualization - true/false (default: true)
  model_path: NN model path (default: best_model_ed7.pth)

Example:
  python rrtnn_batch_test.py mapd.png 100 false
  python rrtnn_batch_test.py mapd.png 10 true best_model_ed7.pth
""")

    # Check PyTorch
    try:
        if torch.cuda.is_available():
            print(f"PyTorch CUDA: {torch.cuda.get_device_name(0)}")
        else:
            print("PyTorch CPU only (GPU recommended for faster inference)")
    except:
        print("PyTorch check failed")

    seed = 42

    # Run batch test
    run_batch_test(
        map_path=map_path,
        model_path=model_path,
        num_tests=num_tests,
        start_config=Config(100, 100, 0),
        goal_config=Config(700, 500, math.pi / 2),
        robot_shape='triangle',
        max_iterations=5000,
        planning_safety_margin=6.0,
        plot=plot,
        seed=seed
    )
