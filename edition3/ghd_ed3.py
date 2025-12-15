"""
Hard Dataset Generator for Swept Area Neural Network - Edition 3
進階資料集生成器 - 使用實際運動包絡正規化

核心改動：
✨ 使用實際運動包絡（bounding box）進行正規化
   norm_x = abs(start_min_x - end_max_x)
   norm_y = abs(start_min_y - end_max_y)

優點：
- 自適應不同大小的物體
- 適應不同的 workspace 大小

取捨：
- 絕對尺度信息丟失
- 運動幅度混淆（小物體移動 10mm 和大物體移動 1000mm 正規化後看起來一樣）
- 訓練不一致（不同樣本的正規化尺度差異巨大）
"""

import numpy as np
import math
from typing import List, Tuple, Dict
from dataclasses import dataclass
import os
import json
from tqdm import tqdm
import matplotlib.pyplot as plt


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
    """多邊形類別（支援凹多邊形）"""
    def __init__(self, x: float, y: float, theta: float, vertices: List[Tuple[float, float]]):
        self.x = x
        self.y = y
        self.theta = theta
        self.vertices = vertices
        self.triangles = self._triangulate()

    def _triangulate(self) -> List[Triangle]:
        """Ear clipping 三角化"""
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


class ShapeLibrary:
    """形狀庫 - 提供多種不同形狀"""

    @staticmethod
    def get_L_shape(scale: float = 1.0) -> List[Tuple[float, float]]:
        """L 型"""
        base = 30 * scale
        return [
            (-base, -base),
            (-base, base/3),
            (base/3, base/3),
            (base/3, base),
            (base, base),
            (base, -base)
        ]

    @staticmethod
    def get_T_shape(scale: float = 1.0) -> List[Tuple[float, float]]:
        """T 型"""
        base = 30 * scale
        return [
            (-base, -base/3),
            (-base, base/3),
            (-base/3, base/3),
            (-base/3, base),
            (base/3, base),
            (base/3, base/3),
            (base, base/3),
            (base, -base/3)
        ]

    @staticmethod
    def get_U_shape(scale: float = 1.0) -> List[Tuple[float, float]]:
        """U 型"""
        base = 30 * scale
        return [
            (-base, -base),
            (-base, base),
            (-base/2, base),
            (-base/2, -base/2),
            (base/2, -base/2),
            (base/2, base),
            (base, base),
            (base, -base)
        ]

    @staticmethod
    def get_plus_shape(scale: float = 1.0) -> List[Tuple[float, float]]:
        """+ 型"""
        base = 30 * scale
        w = base / 3
        return [
            (-w, -base),
            (-w, -w),
            (-base, -w),
            (-base, w),
            (-w, w),
            (-w, base),
            (w, base),
            (w, w),
            (base, w),
            (base, -w),
            (w, -w),
            (w, -base)
        ]

    @staticmethod
    def get_star_shape(scale: float = 1.0, n_points: int = 5) -> List[Tuple[float, float]]:
        """星形"""
        base = 35 * scale
        vertices = []
        for i in range(n_points * 2):
            angle = i * np.pi / n_points
            radius = base if i % 2 == 0 else base * 0.4
            x = radius * np.cos(angle - np.pi/2)
            y = radius * np.sin(angle - np.pi/2)
            vertices.append((x, y))
        return vertices

    @staticmethod
    def get_arrow_shape(scale: float = 1.0) -> List[Tuple[float, float]]:
        """箭頭形"""
        base = 30 * scale
        return [
            (-base, -base/3),
            (base/2, -base/3),
            (base/2, -base),
            (base, 0),
            (base/2, base),
            (base/2, base/3),
            (-base, base/3)
        ]

    @staticmethod
    def get_rectangle(scale: float = 1.0, aspect_ratio: float = 2.0) -> List[Tuple[float, float]]:
        """矩形（可調長寬比）"""
        w = 30 * scale * aspect_ratio
        h = 30 * scale
        return [
            (-w, -h),
            (-w, h),
            (w, h),
            (w, -h)
        ]

    @staticmethod
    def get_triangle(scale: float = 1.0) -> List[Tuple[float, float]]:
        """三角形"""
        base = 40 * scale
        return [
            (0, base),
            (-base * 0.866, -base/2),
            (base * 0.866, -base/2)
        ]

    @staticmethod
    def get_random_convex_polygon(scale: float = 1.0, n_vertices: int = None) -> List[Tuple[float, float]]:
        """隨機凸多邊形"""
        if n_vertices is None:
            n_vertices = np.random.randint(5, 10)

        base = 35 * scale
        angles = np.sort(np.random.uniform(0, 2*np.pi, n_vertices))
        radii = np.random.uniform(0.6, 1.0, n_vertices) * base

        vertices = []
        for angle, radius in zip(angles, radii):
            x = radius * np.cos(angle)
            y = radius * np.sin(angle)
            vertices.append((x, y))

        return vertices


class SweptAreaGenerator:
    """Swept Area 生成器"""

    @staticmethod
    def interpolate_path(config0: Config, config1: Config, steps: int) -> List[Config]:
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


class HardDatasetGenerator:
    """進階資料集生成器 - Edition 3 (Bounding Box Normalization)"""

    def __init__(self,
                 image_size: int = 128,
                 workspace_min: float = 0.0,
                 workspace_max: float = 700.0):
        self.image_size = image_size
        self.workspace_min = workspace_min
        self.workspace_max = workspace_max
        self.workspace_range = workspace_max - workspace_min
        self.shape_lib = ShapeLibrary()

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

    def generate_swept_area_mask(self, polygon: Polygon, config0: Config, config1: Config,
                                 interpolation_steps: int = 100) -> np.ndarray:
        mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        path = SweptAreaGenerator.interpolate_path(config0, config1, interpolation_steps)

        for config in path:
            polygon.set_config(config)
            vertices = polygon.get_global_vertices()
            polygon_mask = self.polygon_to_mask(vertices)
            mask = np.maximum(mask, polygon_mask)

        return mask

    def sample_shape(self, difficulty: str = 'medium') -> Tuple[List[Tuple[float, float]], str, float]:
        """根據難度採樣形狀

        Returns:
            (vertices, shape_name, scale)
        """
        if difficulty == 'easy':
            shapes = ['L', 'rectangle', 'triangle']
            scale_range = (0.8, 1.2)

        elif difficulty == 'medium':
            shapes = ['L', 'T', 'U', 'rectangle', 'triangle', 'arrow']
            scale_range = (0.6, 1.5)

        else:  # hard
            shapes = ['L', 'T', 'U', 'plus', 'star', 'arrow', 'random_convex']
            scale_range = (0.4, 2.0)

        shape_name = np.random.choice(shapes)
        scale = np.random.uniform(*scale_range)

        if shape_name == 'L':
            vertices = self.shape_lib.get_L_shape(scale)
        elif shape_name == 'T':
            vertices = self.shape_lib.get_T_shape(scale)
        elif shape_name == 'U':
            vertices = self.shape_lib.get_U_shape(scale)
        elif shape_name == 'plus':
            vertices = self.shape_lib.get_plus_shape(scale)
        elif shape_name == 'star':
            n_points = np.random.choice([5, 6, 7, 8])
            vertices = self.shape_lib.get_star_shape(scale, n_points)
        elif shape_name == 'arrow':
            vertices = self.shape_lib.get_arrow_shape(scale)
        elif shape_name == 'rectangle':
            aspect = np.random.uniform(1.5, 3.5)
            vertices = self.shape_lib.get_rectangle(scale, aspect)
        elif shape_name == 'triangle':
            vertices = self.shape_lib.get_triangle(scale)
        else:  # random_convex
            n_vertices = np.random.randint(5, 12)
            vertices = self.shape_lib.get_random_convex_polygon(scale, n_vertices)

        return vertices, shape_name, scale

    def sample_motion_parameters_stratified(self) -> Tuple[Config, Config, str, int]:
        """分層距離採樣"""
        x0 = np.random.uniform(150, 550)
        y0 = np.random.uniform(150, 400)
        theta0 = np.random.uniform(0, 2 * np.pi)
        start_config = Config(x0, y0, theta0)

        distance_category = np.random.choice([
            'very_short',
            'short',
            'medium',
            'long',
            'very_long'
        ], p=[0.15, 0.25, 0.30, 0.20, 0.10])

        if distance_category == 'very_short':
            distance = np.random.uniform(20, 100)
        elif distance_category == 'short':
            distance = np.random.uniform(100, 200)
        elif distance_category == 'medium':
            distance = np.random.uniform(200, 350)
        elif distance_category == 'long':
            distance = np.random.uniform(350, 500)
        else:  # very_long
            distance = np.random.uniform(500, 650)

        direction_angle = np.random.uniform(0, 2 * np.pi)
        dx = distance * np.cos(direction_angle)
        dy = distance * np.sin(direction_angle)

        x1 = x0 + dx
        y1 = y0 + dy
        theta1 = theta0 + np.random.uniform(-np.pi, np.pi)

        x1 = np.clip(x1, 100, 600)
        y1 = np.clip(y1, 100, 500)

        end_config = Config(x1, y1, theta1)
        interpolation_steps = max(50, min(300, int(distance / 3)))

        return start_config, end_config, distance_category, interpolation_steps

    def generate_single_sample(self,
                               difficulty: str = 'medium',
                               motion_type: str = None,
                               interpolation_steps: int = 150,
                               use_stratified_sampling: bool = True) -> Dict:
        """生成單筆樣本 - Edition 3 正規化"""

        # 採樣形狀
        shape_vertices, shape_name, scale = self.sample_shape(difficulty)

        # 採樣運動
        if use_stratified_sampling and motion_type is None:
            start_config, end_config, distance_category, interpolation_steps = \
                self.sample_motion_parameters_stratified()
            motion_info = distance_category
        else:
            if motion_type is None:
                motion_type = 'random'
            start_config = Config(
                np.random.uniform(150, 550),
                np.random.uniform(150, 400),
                np.random.uniform(0, 2 * np.pi)
            )
            end_config = Config(
                np.random.uniform(100, 600),
                np.random.uniform(100, 500),
                np.random.uniform(0, 2 * np.pi)
            )
            motion_info = motion_type

        # 創建多邊形
        polygon = Polygon(0, 0, 0, shape_vertices)

        # 生成 masks
        swept_mask = self.generate_swept_area_mask(polygon, start_config, end_config, interpolation_steps)

        polygon.set_config(start_config)
        start_vertices = polygon.get_global_vertices()
        start_mask = self.polygon_to_mask(start_vertices)

        polygon.set_config(end_config)
        end_vertices = polygon.get_global_vertices()
        end_mask = self.polygon_to_mask(end_vertices)

        # ⭐⭐⭐ Edition 3 核心改動：使用實際運動包絡正規化 ⭐⭐⭐

        # 計算起點物體的 bounding box
        start_xs = [v[0] for v in start_vertices]
        start_ys = [v[1] for v in start_vertices]
        start_min_x = min(start_xs)
        start_max_x = max(start_xs)
        start_min_y = min(start_ys)
        start_max_y = max(start_ys)

        # 計算終點物體的 bounding box
        end_xs = [v[0] for v in end_vertices]
        end_ys = [v[1] for v in end_vertices]
        end_min_x = min(end_xs)
        end_max_x = max(end_xs)
        end_min_y = min(end_ys)
        end_max_y = max(end_ys)

        # 計算運動包絡正規化尺度
        # 使用起點最小值到終點最大值的距離（包含物體大小）
        norm_x = abs(start_min_x - end_max_x)
        norm_y = abs(start_min_y - end_max_y)

        # 避免除以零（當物體幾乎不移動時）
        norm_x = max(norm_x, 1.0)
        norm_y = max(norm_y, 1.0)

        # 計算運動 delta
        dx = end_config.x - start_config.x
        dy = end_config.y - start_config.y
        dtheta = end_config.theta - start_config.theta

        # 使用運動包絡正規化
        delta_pose_normalized = np.array([
            dx / norm_x,
            dy / norm_y,
            dtheta / (2 * np.pi)
        ], dtype=np.float32)

        # 起點和終點位置也使用相同的正規化（相對於各自的包絡）
        # 注意：這裡我們仍然保存絕對位置信息，只是 delta 使用了新的正規化
        start_pose_normalized = np.array([
            start_config.x / self.workspace_max,
            start_config.y / self.workspace_max,
            start_config.theta / (2 * np.pi)
        ], dtype=np.float32)

        end_pose_normalized = np.array([
            end_config.x / self.workspace_max,
            end_config.y / self.workspace_max,
            end_config.theta / (2 * np.pi)
        ], dtype=np.float32)

        # 計算實際的運動距離
        actual_distance = np.sqrt(dx**2 + dy**2)

        return {
            'shape_vertices': np.array(shape_vertices),
            'shape_name': shape_name,
            'shape_scale': scale,
            'start_pose': start_pose_normalized,
            'end_pose': end_pose_normalized,
            'delta_pose': delta_pose_normalized,  # ⭐ 新增：預計算的 delta
            'normalization_scale': np.array([norm_x, norm_y], dtype=np.float32),  # ⭐ 新增：正規化尺度
            'start_mask': start_mask,
            'end_mask': end_mask,
            'swept_mask': swept_mask,
            'motion_type': motion_info,
            'difficulty': difficulty,
            'interpolation_steps': interpolation_steps,
            'actual_distance': actual_distance,
            # ⭐ 新增：物體邊界框信息（用於分析）
            'start_bbox': np.array([start_min_x, start_min_y, start_max_x, start_max_y], dtype=np.float32),
            'end_bbox': np.array([end_min_x, end_min_y, end_max_x, end_max_y], dtype=np.float32)
        }

    def generate_dataset(self,
                        n_samples: int = 10000,
                        difficulty_distribution: Dict[str, float] = None,
                        interpolation_steps: int = 150,
                        save_dir: str = 'dataset_ed3',
                        visualize_every: int = 100,
                        use_stratified_sampling: bool = True):
        """生成資料集 - Edition 3"""

        if difficulty_distribution is None:
            difficulty_distribution = {
                'easy': 0.2,
                'medium': 0.5,
                'hard': 0.3
            }

        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(f'{save_dir}/samples', exist_ok=True)
        os.makedirs(f'{save_dir}/visualizations', exist_ok=True)

        config = {
            'edition': 3,
            'image_size': self.image_size,
            'workspace_min': self.workspace_min,
            'workspace_max': self.workspace_max,
            'n_samples': n_samples,
            'difficulty_distribution': difficulty_distribution,
            'interpolation_steps': interpolation_steps if not use_stratified_sampling else 'dynamic',
            'use_stratified_sampling': use_stratified_sampling,
            'pose_normalization': {
                'method': 'bounding_box_envelope',
                'description': '使用實際運動包絡（bounding box）進行正規化',
                'formula': {
                    'norm_x': 'abs(start_min_x - end_max_x)',
                    'norm_y': 'abs(start_min_y - end_max_y)',
                    'delta_x_normalized': 'delta_x / norm_x',
                    'delta_y_normalized': 'delta_y / norm_y'
                },
                'advantages': [
                    '自適應不同大小的物體',
                    '適應不同的 workspace 大小'
                ],
                'trade_offs': [
                    '絕對尺度信息丟失',
                    '運動幅度混淆（小物體移動 10mm 和大物體移動 1000mm 正規化後看起來一樣）',
                    '訓練不一致（不同樣本的正規化尺度差異巨大）'
                ]
            }
        }

        if use_stratified_sampling:
            config['distance_bins'] = {
                'very_short': '0-100',
                'short': '100-200',
                'medium': '200-350',
                'long': '350-500',
                'very_long': '500-650'
            }

        with open(f'{save_dir}/config.json', 'w') as f:
            json.dump(config, f, indent=2)

        difficulties = list(difficulty_distribution.keys())
        diff_probs = list(difficulty_distribution.values())

        print(f"開始生成 {n_samples} 筆資料 (Edition 3 - Bounding Box Normalization)...")
        print(f"圖像大小: {self.image_size}x{self.image_size}")
        print(f"採樣策略: {'分層距離採樣' if use_stratified_sampling else '傳統運動類型採樣'}")
        print(f"正規化方法: 實際運動包絡（Bounding Box）")
        print(f"插值步數: {'動態 (50-300)' if use_stratified_sampling else interpolation_steps}")
        print(f"難度分布: {difficulty_distribution}")

        # 統計
        stats = {
            'shapes': {},
            'motions': {},
            'difficulties': {d: 0 for d in difficulties},
            'distances': [],
            'normalization_scales_x': [],
            'normalization_scales_y': []
        }

        for i in tqdm(range(n_samples)):
            difficulty = np.random.choice(difficulties, p=diff_probs)

            sample = self.generate_single_sample(
                difficulty=difficulty,
                interpolation_steps=interpolation_steps,
                use_stratified_sampling=use_stratified_sampling
            )

            # 更新統計
            stats['difficulties'][difficulty] += 1
            shape_name = sample['shape_name']
            motion_type = sample['motion_type']
            stats['shapes'][shape_name] = stats['shapes'].get(shape_name, 0) + 1
            stats['motions'][motion_type] = stats['motions'].get(motion_type, 0) + 1
            stats['distances'].append(float(sample['actual_distance']))
            stats['normalization_scales_x'].append(float(sample['normalization_scale'][0]))
            stats['normalization_scales_y'].append(float(sample['normalization_scale'][1]))

            # 儲存
            np.savez_compressed(
                f'{save_dir}/samples/sample_{i:06d}.npz',
                **sample
            )

            # 視覺化
            if (i + 1) % visualize_every == 0:
                self.visualize_sample(sample, f'{save_dir}/visualizations/sample_{i:06d}.png')

        # 計算距離統計
        distances = np.array(stats['distances'])
        norm_scales_x = np.array(stats['normalization_scales_x'])
        norm_scales_y = np.array(stats['normalization_scales_y'])

        distance_stats = {
            'min': float(np.min(distances)),
            'max': float(np.max(distances)),
            'mean': float(np.mean(distances)),
            'median': float(np.median(distances)),
            'std': float(np.std(distances)),
            'percentiles': {
                '25': float(np.percentile(distances, 25)),
                '50': float(np.percentile(distances, 50)),
                '75': float(np.percentile(distances, 75)),
                '90': float(np.percentile(distances, 90)),
                '95': float(np.percentile(distances, 95))
            }
        }

        # ⭐ 新增：正規化尺度統計
        normalization_stats = {
            'norm_x': {
                'min': float(np.min(norm_scales_x)),
                'max': float(np.max(norm_scales_x)),
                'mean': float(np.mean(norm_scales_x)),
                'median': float(np.median(norm_scales_x)),
                'std': float(np.std(norm_scales_x))
            },
            'norm_y': {
                'min': float(np.min(norm_scales_y)),
                'max': float(np.max(norm_scales_y)),
                'mean': float(np.mean(norm_scales_y)),
                'median': float(np.median(norm_scales_y)),
                'std': float(np.std(norm_scales_y))
            }
        }

        stats['distance_statistics'] = distance_stats
        stats['normalization_statistics'] = normalization_stats

        # 儲存統計
        with open(f'{save_dir}/stats.json', 'w') as f:
            json.dump(stats, f, indent=2)

        print(f"\n✓ Edition 3 資料集生成完成！")
        print(f"  儲存位置: {save_dir}/")
        print(f"  樣本數量: {n_samples}")
        print(f"\n統計資訊:")
        print(f"  形狀分布: {stats['shapes']}")
        print(f"  運動分布: {stats['motions']}")
        print(f"  難度分布: {stats['difficulties']}")
        print(f"\n距離統計:")
        print(f"  範圍: {distance_stats['min']:.1f} - {distance_stats['max']:.1f}")
        print(f"  平均: {distance_stats['mean']:.1f} ± {distance_stats['std']:.1f}")
        print(f"  中位數: {distance_stats['median']:.1f}")
        print(f"\n⭐ 正規化尺度統計:")
        print(f"  Norm X: {normalization_stats['norm_x']['mean']:.1f} ± {normalization_stats['norm_x']['std']:.1f}")
        print(f"         範圍 [{normalization_stats['norm_x']['min']:.1f}, {normalization_stats['norm_x']['max']:.1f}]")
        print(f"  Norm Y: {normalization_stats['norm_y']['mean']:.1f} ± {normalization_stats['norm_y']['std']:.1f}")
        print(f"         範圍 [{normalization_stats['norm_y']['min']:.1f}, {normalization_stats['norm_y']['max']:.1f}]")

    def visualize_sample(self, sample: Dict, save_path: str = None):
        """視覺化樣本"""
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))

        axes[0].imshow(sample['start_mask'], cmap='Blues', origin='lower')
        axes[0].set_title('Start Pose')
        axes[0].axis('off')

        axes[1].imshow(sample['end_mask'], cmap='Greens', origin='lower')
        axes[1].set_title('End Pose')
        axes[1].axis('off')

        axes[2].imshow(sample['swept_mask'], cmap='Reds', origin='lower')
        axes[2].set_title('Swept Area (GT)')
        axes[2].axis('off')

        overlay = np.zeros((self.image_size, self.image_size, 3))
        overlay[:, :, 0] = sample['start_mask'] * 0.5
        overlay[:, :, 1] = sample['end_mask'] * 0.5
        overlay[:, :, 2] = sample['swept_mask'] * 0.3
        axes[3].imshow(overlay, origin='lower')
        axes[3].set_title('Overlay')
        axes[3].axis('off')

        info = f"Shape: {sample['shape_name']} (scale={sample['shape_scale']:.2f})\n"
        info += f"Motion: {sample['motion_type']}, Difficulty: {sample['difficulty']}\n"

        # 顯示 delta 和正規化尺度
        delta = sample['delta_pose']
        norm_scale = sample['normalization_scale']

        if 'actual_distance' in sample:
            info += f"Distance: {sample['actual_distance']:.1f}, "
        info += f"Δ: ({delta[0]:.3f}, {delta[1]:.3f}, {delta[2]:.3f})\n"
        info += f"Norm Scale: ({norm_scale[0]:.1f}, {norm_scale[1]:.1f})"

        fig.suptitle(info, fontsize=10, family='monospace')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            plt.close()
        else:
            plt.show()


def main():
    """主程式"""
    generator = HardDatasetGenerator(
        image_size=128,
        workspace_min=0.0,
        workspace_max=700.0
    )

    print("=" * 60)
    print("Edition 3 資料集生成 - Bounding Box Normalization")
    print("=" * 60)

    generator.generate_dataset(
        n_samples=20000,
        difficulty_distribution={
            'easy': 0.2,
            'medium': 0.5,
            'hard': 0.3
        },
        save_dir='dataset_ed3',
        visualize_every=100,
        use_stratified_sampling=True
    )

    print("\n" + "=" * 60)
    print("Edition 3 完成！")
    print("核心特點：使用實際運動包絡（bounding box）進行正規化")
    print("=" * 60)


if __name__ == '__main__':
    main()
