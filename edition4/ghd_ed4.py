"""
Edition 4: Scale-Aware Dataset Generator
尺度感知数据集生成器 - 真正的泛化解决方案

核心改进：
1. 相对归一化（百分比而非绝对值）
2. 显式尺度特征（物体大小、运动幅度）
3. 多样化的尺度分布（小物体到大物体）

这样可以泛化到训练时未见过的尺度！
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
    def get_rectangle(scale: float = 1.0, aspect_ratio: float = 2.0) -> List[Tuple[float, float]]:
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
        base = 40 * scale
        return [
            (0, base),
            (-base * 0.866, -base/2),
            (base * 0.866, -base/2)
        ]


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


class ScaleAwareDatasetGenerator:
    """Edition 4: 尺度感知数据集生成器"""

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
        """根據難度採樣形狀"""
        if difficulty == 'easy':
            shapes = ['L', 'rectangle', 'triangle']
            scale_range = (0.8, 1.2)
        elif difficulty == 'medium':
            shapes = ['L', 'T', 'U', 'rectangle', 'triangle']
            scale_range = (0.6, 1.5)
        else:  # hard
            shapes = ['L', 'T', 'U', 'rectangle', 'triangle']
            scale_range = (0.4, 2.5)  # ⭐ 更大的尺度范围

        shape_name = np.random.choice(shapes)
        scale = np.random.uniform(*scale_range)

        if shape_name == 'L':
            vertices = self.shape_lib.get_L_shape(scale)
        elif shape_name == 'T':
            vertices = self.shape_lib.get_T_shape(scale)
        elif shape_name == 'U':
            vertices = self.shape_lib.get_U_shape(scale)
        elif shape_name == 'rectangle':
            aspect = np.random.uniform(1.5, 3.5)
            vertices = self.shape_lib.get_rectangle(scale, aspect)
        else:  # triangle
            vertices = self.shape_lib.get_triangle(scale)

        return vertices, shape_name, scale

    def sample_motion_parameters(self) -> Tuple[Config, Config, str, int]:
        """
        ⭐ Edition 4 改进的运动采样
        扩大距离范围，确保能覆盖更大的运动
        """
        x0 = np.random.uniform(150, 550)
        y0 = np.random.uniform(150, 400)
        theta0 = np.random.uniform(0, 2 * np.pi)
        start_config = Config(x0, y0, theta0)

        # ⭐ 扩大距离范围到 1000 mm
        distance_category = np.random.choice([
            'very_short',  # 0-100
            'short',       # 100-200
            'medium',      # 200-350
            'long',        # 350-500
            'very_long',   # 500-700
            'ultra_long'   # 700-1000
        ], p=[0.10, 0.20, 0.30, 0.20, 0.15, 0.05])

        if distance_category == 'very_short':
            distance = np.random.uniform(20, 100)
        elif distance_category == 'short':
            distance = np.random.uniform(100, 200)
        elif distance_category == 'medium':
            distance = np.random.uniform(200, 350)
        elif distance_category == 'long':
            distance = np.random.uniform(350, 500)
        elif distance_category == 'very_long':
            distance = np.random.uniform(500, 700)
        else:  # ultra_long
            distance = np.random.uniform(700, 1000)  # ⭐ 扩大到 1000

        direction_angle = np.random.uniform(0, 2 * np.pi)
        dx = distance * np.cos(direction_angle)
        dy = distance * np.sin(direction_angle)

        x1 = x0 + dx
        y1 = y0 + dy
        theta1 = theta0 + np.random.uniform(-np.pi, np.pi)

        x1 = np.clip(x1, 100, 600)
        y1 = np.clip(y1, 100, 500)

        end_config = Config(x1, y1, theta1)
        interpolation_steps = max(50, min(500, int(distance / 2)))

        return start_config, end_config, distance_category, interpolation_steps

    def compute_scale_features(self, start_bbox, end_bbox, delta_x, delta_y, delta_theta):
        """
        ⭐ Edition 4 核心：计算尺度特征

        Returns:
            scale_features: [6] numpy array
                [0]: log(物体尺寸)
                [1]: log(运动距离)
                [2]: 相对运动幅度（运动距离 / 物体尺寸）
                [3]: 运动方向 X
                [4]: 运动方向 Y
                [5]: |角度变化|
        """
        # 1. 物体尺寸
        object_width = (start_bbox[2] - start_bbox[0] + end_bbox[2] - end_bbox[0]) / 2
        object_height = (start_bbox[3] - start_bbox[1] + end_bbox[3] - end_bbox[1]) / 2
        object_size = np.sqrt(object_width**2 + object_height**2)
        log_object_size = np.log1p(object_size)  # log(1 + size)

        # 2. 运动距离
        distance = np.sqrt(delta_x**2 + delta_y**2)
        log_distance = np.log1p(distance)

        # 3. 相对运动幅度
        relative_motion = distance / (object_size + 1e-6)

        # 4. 运动方向（归一化）
        if distance > 1e-6:
            motion_dir_x = delta_x / distance
            motion_dir_y = delta_y / distance
        else:
            motion_dir_x = 0.0
            motion_dir_y = 0.0

        # 5. 角度变化
        abs_delta_theta = abs(delta_theta)

        return np.array([
            log_object_size,
            log_distance,
            relative_motion,
            motion_dir_x,
            motion_dir_y,
            abs_delta_theta
        ], dtype=np.float32)

    def generate_single_sample(self,
                               difficulty: str = 'medium',
                               interpolation_steps: int = 150) -> Dict:
        """生成單筆樣本 - Edition 4"""

        # 採樣形狀
        shape_vertices, shape_name, scale = self.sample_shape(difficulty)

        # 採樣運動
        start_config, end_config, distance_category, interpolation_steps = \
            self.sample_motion_parameters()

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

        # 计算 bounding box
        start_xs = [v[0] for v in start_vertices]
        start_ys = [v[1] for v in start_vertices]
        start_bbox = [min(start_xs), min(start_ys), max(start_xs), max(start_ys)]

        end_xs = [v[0] for v in end_vertices]
        end_ys = [v[1] for v in end_vertices]
        end_bbox = [min(end_xs), min(end_ys), max(end_xs), max(end_ys)]

        # 计算物体尺寸（用于归一化）
        object_width = (start_bbox[2] - start_bbox[0] + end_bbox[2] - end_bbox[0]) / 2
        object_height = (start_bbox[3] - start_bbox[1] + end_bbox[3] - end_bbox[1]) / 2
        object_size = np.sqrt(object_width**2 + object_height**2)

        # 计算运动 delta
        delta_x = end_config.x - start_config.x
        delta_y = end_config.y - start_config.y
        delta_theta = end_config.theta - start_config.theta
        distance = np.sqrt(delta_x**2 + delta_y**2)

        # ⭐ Edition 4 核心：相对归一化（百分比）
        # 用物体尺寸归一化，而不是 workspace
        delta_x_normalized = delta_x / (object_size + 1e-6)
        delta_y_normalized = delta_y / (object_size + 1e-6)
        delta_theta_normalized = delta_theta / (2 * np.pi)

        delta_pose_normalized = np.array([
            delta_x_normalized,
            delta_y_normalized,
            delta_theta_normalized
        ], dtype=np.float32)

        # ⭐ Edition 4 核心：尺度特征
        scale_features = self.compute_scale_features(
            start_bbox, end_bbox, delta_x, delta_y, delta_theta
        )

        return {
            'shape_vertices': np.array(shape_vertices),
            'shape_name': shape_name,
            'shape_scale': scale,
            'start_mask': start_mask,
            'end_mask': end_mask,
            'swept_mask': swept_mask,
            'delta_pose': delta_pose_normalized,  # 相对归一化
            'scale_features': scale_features,  # ⭐ 新增：尺度特征
            'motion_type': distance_category,
            'difficulty': difficulty,
            'interpolation_steps': interpolation_steps,
            'actual_distance': distance,
            'object_size': object_size,  # 记录物体尺寸
            'start_bbox': np.array(start_bbox, dtype=np.float32),
            'end_bbox': np.array(end_bbox, dtype=np.float32)
        }

    def generate_dataset(self,
                        n_samples: int = 10000,
                        difficulty_distribution: Dict[str, float] = None,
                        save_dir: str = 'dataset_ed4',
                        visualize_every: int = 100):
        """生成資料集 - Edition 4"""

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
            'edition': 4,
            'image_size': self.image_size,
            'workspace_min': self.workspace_min,
            'workspace_max': self.workspace_max,
            'n_samples': n_samples,
            'difficulty_distribution': difficulty_distribution,
            'normalization': {
                'method': 'scale_aware',
                'description': '相对归一化（百分比）+ 显式尺度特征',
                'delta_normalization': 'delta / object_size',
                'scale_features': [
                    'log(object_size)',
                    'log(distance)',
                    'relative_motion (distance / object_size)',
                    'motion_dir_x',
                    'motion_dir_y',
                    'abs(delta_theta)'
                ]
            },
            'motion_range': {
                'max_distance': 1000,
                'scale_range': [0.4, 2.5]
            }
        }

        with open(f'{save_dir}/config.json', 'w') as f:
            json.dump(config, f, indent=2)

        difficulties = list(difficulty_distribution.keys())
        diff_probs = list(difficulty_distribution.values())

        print(f"開始生成 {n_samples} 筆資料 (Edition 4 - Scale-Aware)...")
        print(f"圖像大小: {self.image_size}x{self.image_size}")
        print(f"正規化方法: 相對歸一化 + 顯式尺度特徵")
        print(f"運動範圍: 20-1000 mm")
        print(f"尺度範圍: 0.4-2.5x")
        print(f"難度分布: {difficulty_distribution}")

        # 統計
        stats = {
            'shapes': {},
            'motions': {},
            'difficulties': {d: 0 for d in difficulties},
            'distances': [],
            'object_sizes': [],
            'relative_motions': []
        }

        for i in tqdm(range(n_samples)):
            difficulty = np.random.choice(difficulties, p=diff_probs)

            sample = self.generate_single_sample(difficulty=difficulty)

            # 更新統計
            stats['difficulties'][difficulty] += 1
            shape_name = sample['shape_name']
            motion_type = sample['motion_type']
            stats['shapes'][shape_name] = stats['shapes'].get(shape_name, 0) + 1
            stats['motions'][motion_type] = stats['motions'].get(motion_type, 0) + 1
            stats['distances'].append(float(sample['actual_distance']))
            stats['object_sizes'].append(float(sample['object_size']))
            stats['relative_motions'].append(float(sample['scale_features'][2]))  # relative_motion

            # 儲存
            np.savez_compressed(
                f'{save_dir}/samples/sample_{i:06d}.npz',
                **sample
            )

            # 視覺化
            if (i + 1) % visualize_every == 0:
                self.visualize_sample(sample, f'{save_dir}/visualizations/sample_{i:06d}.png')

        # 計算統計
        distances = np.array(stats['distances'])
        object_sizes = np.array(stats['object_sizes'])
        relative_motions = np.array(stats['relative_motions'])

        stats['distance_statistics'] = {
            'min': float(np.min(distances)),
            'max': float(np.max(distances)),
            'mean': float(np.mean(distances)),
            'median': float(np.median(distances)),
            'std': float(np.std(distances))
        }

        stats['object_size_statistics'] = {
            'min': float(np.min(object_sizes)),
            'max': float(np.max(object_sizes)),
            'mean': float(np.mean(object_sizes)),
            'median': float(np.median(object_sizes)),
            'std': float(np.std(object_sizes))
        }

        stats['relative_motion_statistics'] = {
            'min': float(np.min(relative_motions)),
            'max': float(np.max(relative_motions)),
            'mean': float(np.mean(relative_motions)),
            'median': float(np.median(relative_motions)),
            'std': float(np.std(relative_motions))
        }

        # 儲存統計
        with open(f'{save_dir}/stats.json', 'w') as f:
            json.dump(stats, f, indent=2)

        print(f"\n✓ Edition 4 資料集生成完成！")
        print(f"  儲存位置: {save_dir}/")
        print(f"  樣本數量: {n_samples}")
        print(f"\n統計資訊:")
        print(f"  形狀分布: {stats['shapes']}")
        print(f"  運動分布: {stats['motions']}")
        print(f"  難度分布: {stats['difficulties']}")
        print(f"\n距離統計: {stats['distance_statistics']['mean']:.1f} ± {stats['distance_statistics']['std']:.1f} mm")
        print(f"  範圍: [{stats['distance_statistics']['min']:.1f}, {stats['distance_statistics']['max']:.1f}]")
        print(f"\n物體尺寸統計: {stats['object_size_statistics']['mean']:.1f} ± {stats['object_size_statistics']['std']:.1f}")
        print(f"  範圍: [{stats['object_size_statistics']['min']:.1f}, {stats['object_size_statistics']['max']:.1f}]")
        print(f"\n相對運動幅度: {stats['relative_motion_statistics']['mean']:.2f} ± {stats['relative_motion_statistics']['std']:.2f}")
        print(f"  範圍: [{stats['relative_motion_statistics']['min']:.2f}, {stats['relative_motion_statistics']['max']:.2f}]")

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
        info += f"Motion: {sample['motion_type']}, Distance: {sample['actual_distance']:.1f} mm\n"
        info += f"Object Size: {sample['object_size']:.1f}, Relative Motion: {sample['scale_features'][2]:.2f}"

        fig.suptitle(info, fontsize=10, family='monospace')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            plt.close()
        else:
            plt.show()


def main():
    """主程式"""
    generator = ScaleAwareDatasetGenerator(
        image_size=128,
        workspace_min=0.0,
        workspace_max=700.0
    )

    print("=" * 60)
    print("Edition 4 資料集生成 - Scale-Aware")
    print("=" * 60)

    generator.generate_dataset(
        n_samples=20000,
        difficulty_distribution={
            'easy': 0.2,
            'medium': 0.5,
            'hard': 0.3
        },
        save_dir='dataset_ed4',
        visualize_every=100
    )

    print("\n" + "=" * 60)
    print("Edition 4 完成！")
    print("核心特點：相對歸一化 + 顯式尺度特徵")
    print("=" * 60)


if __name__ == '__main__':
    main()
