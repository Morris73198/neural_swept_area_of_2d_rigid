"""
Edition 6 数据集生成器 - 纯视觉输入（无Motion）

说明：
⭐ 数据格式与 Edition 5 完全相同
⭐ 包含 start_mask, end_mask, swept_mask, delta_pose
⭐ 但在训练时只使用 start_mask 和 end_mask
⭐ 不使用 delta_pose (motion) 信息

注意：
- 可以直接使用 Edition 5 的数据集（dataset_ed5）
- 本脚本生成的数据也可用于 Edition 5
- 主要区别在于训练时是否使用 motion 信息
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Dict
import json
import os
from tqdm import tqdm
import matplotlib.pyplot as plt


@dataclass
class Config:
    """配置 (x, y, theta)"""
    x: float
    y: float
    theta: float


class Polygon:
    """多边形类"""
    def __init__(self, x: float, y: float, theta: float, vertices: List[Tuple[float, float]]):
        self.x = x
        self.y = y
        self.theta = theta
        self.vertices = vertices

    def get_global_vertices(self) -> List[Tuple[float, float]]:
        cos_theta = np.cos(self.theta)
        sin_theta = np.sin(self.theta)

        global_vertices = []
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
    """形状库"""

    @staticmethod
    def get_L_shape(scale: float = 1.0) -> List[Tuple[float, float]]:
        base = [
            (-53.17, 81.17), (-70.17, -47.83), (94.83, -63.83),
            (90.83, -30.83), (-29.17, -12.83), (-33.17, -74.17)
        ]
        return [(x * scale, y * scale) for x, y in base]

    @staticmethod
    def get_T_shape(scale: float = 1.0) -> List[Tuple[float, float]]:
        base = [
            (-60, 40), (-60, 20), (-20, 20), (-20, -60),
            (20, -60), (20, 20), (60, 20), (60, 40)
        ]
        return [(x * scale, y * scale) for x, y in base]

    @staticmethod
    def get_U_shape(scale: float = 1.0) -> List[Tuple[float, float]]:
        base = [
            (-50, 60), (-50, -60), (-30, -60), (-30, 40),
            (30, 40), (30, -60), (50, -60), (50, 60)
        ]
        return [(x * scale, y * scale) for x, y in base]

    @staticmethod
    def get_rectangle(scale: float = 1.0, aspect: float = 2.0) -> List[Tuple[float, float]]:
        w = 50 * scale
        h = w / aspect
        return [(-w, -h), (-w, h), (w, h), (w, -h)]

    @staticmethod
    def get_triangle(scale: float = 1.0) -> List[Tuple[float, float]]:
        base = [(0, 60), (-52, -30), (52, -30)]
        return [(x * scale, y * scale) for x, y in base]


class DynamicScalingGenerator:
    """
    Edition 6: 数据集生成器（与 Edition 5 相同）

    核心特性：
    - 物体总是占据图像的固定比例
    - 真正的尺度不变性
    - 数据包含 motion，但训练时不使用
    """

    def __init__(self,
                 image_size: int = 128,
                 target_object_ratio: float = 0.6):
        """
        Args:
            image_size: 图像尺寸
            target_object_ratio: 物体应占据图像的比例（0.6 = 60%）
        """
        self.image_size = image_size
        self.target_object_ratio = target_object_ratio
        self.target_size_pixels = int(image_size * target_object_ratio)  # ~77 像素
        self.shape_lib = ShapeLibrary()

    def compute_bounding_box(self, vertices: List[Tuple[float, float]]) -> Dict:
        """计算 bounding box"""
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
        """
        ⭐ 核心函数：计算起点和终点的联合 bounding box
        """
        all_vertices = start_vertices + end_vertices
        return self.compute_bounding_box(all_vertices)

    def compute_scale_factor(self, combined_bbox: Dict) -> float:
        """
        ⭐ 核心函数：计算缩放因子，使物体占据目标比例

        Returns:
            scale_factor: 缩放因子（输出像素 / 输入mm）
        """
        # 物体的实际尺寸（mm）
        actual_size = max(combined_bbox['width'], combined_bbox['height'])

        # 缩放因子：使物体占 target_size_pixels 像素
        scale_factor = self.target_size_pixels / (actual_size + 1e-6)

        return scale_factor

    def world_to_pixel(self, x: float, y: float,
                       center_x: float, center_y: float,
                       scale_factor: float) -> Tuple[int, int]:
        """
        ⭐ 动态坐标变换

        Args:
            x, y: 世界坐标（mm）
            center_x, center_y: 缩放中心（mm）
            scale_factor: 缩放因子

        Returns:
            px, py: 像素坐标
        """
        # 1. 平移到中心
        dx = x - center_x
        dy = y - center_y

        # 2. 缩放
        dx_scaled = dx * scale_factor
        dy_scaled = dy * scale_factor

        # 3. 映射到图像中心
        px = int(self.image_size / 2 + dx_scaled)
        py = int(self.image_size / 2 - dy_scaled)  # Y 轴翻转

        # 4. 边界检查
        px = np.clip(px, 0, self.image_size - 1)
        py = np.clip(py, 0, self.image_size - 1)

        return px, py

    def polygon_to_mask(self, vertices: List[Tuple[float, float]],
                       center_x: float, center_y: float,
                       scale_factor: float) -> np.ndarray:
        """
        将多边形转换为 mask（使用动态缩放）
        """
        mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)

        # 转换顶点到像素坐标
        pixel_vertices = [
            self.world_to_pixel(x, y, center_x, center_y, scale_factor)
            for x, y in vertices
        ]

        if len(pixel_vertices) < 3:
            return mask

        # 使用扫描线填充
        mask = self._fill_polygon(mask, pixel_vertices)
        return mask

    def _fill_polygon(self, mask: np.ndarray, vertices: List[Tuple[int, int]]) -> np.ndarray:
        """扫描线填充多边形"""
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

    def generate_swept_area_mask(self, polygon: Polygon,
                                 start_config: Config,
                                 end_config: Config,
                                 center_x: float,
                                 center_y: float,
                                 scale_factor: float,
                                 interpolation_steps: int = 150) -> np.ndarray:
        """
        生成 swept area mask（使用动态缩放）
        """
        mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)

        # 插值路径
        for i in range(interpolation_steps + 1):
            t = i / interpolation_steps
            config = Config(
                x=start_config.x + t * (end_config.x - start_config.x),
                y=start_config.y + t * (end_config.y - start_config.y),
                theta=start_config.theta + t * (end_config.theta - start_config.theta)
            )

            polygon.set_config(config)
            vertices = polygon.get_global_vertices()
            polygon_mask = self.polygon_to_mask(vertices, center_x, center_y, scale_factor)
            mask = np.maximum(mask, polygon_mask)

        return mask

    def sample_shape(self, difficulty: str = 'medium') -> Tuple[List[Tuple[float, float]], str, float]:
        """采样形状"""
        if difficulty == 'easy':
            shapes = ['L', 'rectangle', 'triangle']
            scale_range = (0.8, 1.2)
        elif difficulty == 'medium':
            shapes = ['L', 'T', 'U', 'rectangle', 'triangle']
            scale_range = (0.5, 2.0)
        else:  # hard
            shapes = ['L', 'T', 'U', 'rectangle', 'triangle']
            # ⭐ Edition 5: 超大尺度范围！
            scale_range = (0.1, 10.0)  # 10mm 到 1000mm 物体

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

    def sample_motion(self) -> Tuple[Config, Config, float]:
        """
        ⭐ Edition 5: 采样运动（超大范围）

        由于动态缩放，可以采样任意大的运动！
        """
        # 起点：整个空间
        x0 = np.random.uniform(100, 900)
        y0 = np.random.uniform(100, 900)
        theta0 = np.random.uniform(0, 2 * np.pi)
        start_config = Config(x0, y0, theta0)

        # ⭐ 运动距离：超大范围
        distance = np.random.choice([
            np.random.uniform(10, 100),     # 20% - 短距离
            np.random.uniform(100, 300),    # 20% - 中距离
            np.random.uniform(300, 600),    # 30% - 长距离
            np.random.uniform(600, 1000),   # 20% - 超长距离
            np.random.uniform(1000, 3000),  # 10% - 极限距离！
        ], p=[0.2, 0.2, 0.3, 0.2, 0.1])

        # 随机方向
        direction = np.random.uniform(0, 2 * np.pi)
        dx = distance * np.cos(direction)
        dy = distance * np.sin(direction)

        x1 = x0 + dx
        y1 = y0 + dy
        theta1 = theta0 + np.random.uniform(-np.pi, np.pi)

        # 确保在超大空间内（允许大运动）
        x1 = np.clip(x1, -2000, 3000)
        y1 = np.clip(y1, -2000, 3000)

        end_config = Config(x1, y1, theta1)

        return start_config, end_config, distance

    def create_sample(self, difficulty: str = 'medium') -> Dict:
        """
        ⭐ Edition 5 核心函数：创建样本（动态缩放）
        """
        # 1. 采样形状和运动
        shape_vertices, shape_name, shape_scale = self.sample_shape(difficulty)
        start_config, end_config, distance = self.sample_motion()

        # 2. 创建多边形
        polygon = Polygon(0, 0, 0, shape_vertices)

        # 3. 获取起点和终点的全局顶点
        polygon.set_config(start_config)
        start_vertices = polygon.get_global_vertices()

        polygon.set_config(end_config)
        end_vertices = polygon.get_global_vertices()

        # 4. ⭐ 计算联合 bounding box
        combined_bbox = self.compute_combined_bbox(start_vertices, end_vertices)

        # 5. ⭐ 计算动态缩放因子
        scale_factor = self.compute_scale_factor(combined_bbox)

        # 6. 使用动态缩放生成 masks
        center_x = combined_bbox['center_x']
        center_y = combined_bbox['center_y']

        start_mask = self.polygon_to_mask(start_vertices, center_x, center_y, scale_factor)
        end_mask = self.polygon_to_mask(end_vertices, center_x, center_y, scale_factor)

        interpolation_steps = max(50, min(200, int(distance / 5)))
        swept_mask = self.generate_swept_area_mask(
            polygon, start_config, end_config,
            center_x, center_y, scale_factor, interpolation_steps
        )

        # 7. 计算运动特征（归一化）
        delta_x = end_config.x - start_config.x
        delta_y = end_config.y - start_config.y
        delta_theta = end_config.theta - start_config.theta
        delta_theta = np.arctan2(np.sin(delta_theta), np.cos(delta_theta))

        # ⭐ 归一化到 [-1, 1] 相对于 combined_bbox
        bbox_size = max(combined_bbox['width'], combined_bbox['height'])
        delta_x_normalized = delta_x / (bbox_size + 1e-6)
        delta_y_normalized = delta_y / (bbox_size + 1e-6)
        delta_theta_normalized = delta_theta / np.pi

        delta_pose = np.array([delta_x_normalized, delta_y_normalized, delta_theta_normalized])

        return {
            'shape_vertices': np.array(shape_vertices),
            'shape_name': shape_name,
            'shape_scale': shape_scale,
            'start_mask': start_mask,
            'end_mask': end_mask,
            'swept_mask': swept_mask,
            'delta_pose': delta_pose,
            'start_config': (start_config.x, start_config.y, start_config.theta),
            'end_config': (end_config.x, end_config.y, end_config.theta),
            'distance': distance,
            'combined_bbox_size': bbox_size,
            'scale_factor': scale_factor,
            'center_x': center_x,
            'center_y': center_y
        }

    def generate_dataset(self,
                        n_samples: int = 20000,
                        difficulty_distribution: Dict[str, float] = None,
                        save_dir: str = 'dataset_ed5',
                        visualize_every: int = 100):
        """生成数据集"""

        if difficulty_distribution is None:
            difficulty_distribution = {'easy': 0.2, 'medium': 0.5, 'hard': 0.3}

        os.makedirs(save_dir, exist_ok=True)

        print(f"\n{'='*60}")
        print(f"Edition 6 - Dataset Generation (Same as Edition 5)")
        print(f"{'='*60}")
        print(f"Target samples: {n_samples}")
        print(f"Difficulty distribution: {difficulty_distribution}")
        print(f"Image size: {self.image_size}x{self.image_size}")
        print(f"Target object ratio: {self.target_object_ratio} ({self.target_size_pixels} pixels)")
        print(f"Save directory: {save_dir}")
        print(f"{'='*60}\n")

        # 统计数据
        stats = {
            'distances': [],
            'bbox_sizes': [],
            'scale_factors': [],
            'shape_scales': []
        }

        for i in tqdm(range(n_samples), desc="Generating"):
            # 选择难度
            difficulty = np.random.choice(
                list(difficulty_distribution.keys()),
                p=list(difficulty_distribution.values())
            )

            # 创建样本
            sample = self.create_sample(difficulty)

            # 保存
            save_path = os.path.join(save_dir, f'sample_{i:06d}.npz')
            np.savez_compressed(
                save_path,
                start_mask=sample['start_mask'],
                end_mask=sample['end_mask'],
                swept_mask=sample['swept_mask'],
                delta_pose=sample['delta_pose'],
                distance=sample['distance'],
                bbox_size=sample['combined_bbox_size'],
                scale_factor=sample['scale_factor']
            )

            # 统计
            stats['distances'].append(sample['distance'])
            stats['bbox_sizes'].append(sample['combined_bbox_size'])
            stats['scale_factors'].append(sample['scale_factor'])
            stats['shape_scales'].append(sample['shape_scale'])

            # 可视化
            if (i + 1) % visualize_every == 0:
                self._visualize_sample(sample, os.path.join(save_dir, f'vis_{i:06d}.png'))

        # 保存统计
        stats_dict = {
            'distance_statistics': {
                'min': float(np.min(stats['distances'])),
                'max': float(np.max(stats['distances'])),
                'mean': float(np.mean(stats['distances'])),
                'median': float(np.median(stats['distances'])),
                'std': float(np.std(stats['distances'])),
                'percentiles': {
                    '25': float(np.percentile(stats['distances'], 25)),
                    '50': float(np.percentile(stats['distances'], 50)),
                    '75': float(np.percentile(stats['distances'], 75)),
                    '90': float(np.percentile(stats['distances'], 90)),
                    '95': float(np.percentile(stats['distances'], 95)),
                    '99': float(np.percentile(stats['distances'], 99))
                }
            },
            'bbox_size_statistics': {
                'min': float(np.min(stats['bbox_sizes'])),
                'max': float(np.max(stats['bbox_sizes'])),
                'mean': float(np.mean(stats['bbox_sizes'])),
                'median': float(np.median(stats['bbox_sizes'])),
                'std': float(np.std(stats['bbox_sizes']))
            },
            'scale_factor_statistics': {
                'min': float(np.min(stats['scale_factors'])),
                'max': float(np.max(stats['scale_factors'])),
                'mean': float(np.mean(stats['scale_factors'])),
                'median': float(np.median(stats['scale_factors'])),
                'std': float(np.std(stats['scale_factors']))
            },
            'shape_scale_statistics': {
                'min': float(np.min(stats['shape_scales'])),
                'max': float(np.max(stats['shape_scales'])),
                'mean': float(np.mean(stats['shape_scales'])),
                'median': float(np.median(stats['shape_scales'])),
                'std': float(np.std(stats['shape_scales']))
            }
        }

        with open(os.path.join(save_dir, 'stats.json'), 'w') as f:
            json.dump(stats_dict, f, indent=2)

        print(f"\n{'='*60}")
        print("Dataset Generation Complete!")
        print(f"{'='*60}")
        print(f"\nStatistics:")
        print(f"  Distance range: [{stats_dict['distance_statistics']['min']:.1f}, "
              f"{stats_dict['distance_statistics']['max']:.1f}] mm")
        print(f"  Distance 95th percentile: {stats_dict['distance_statistics']['percentiles']['95']:.1f} mm")
        print(f"  BBox size range: [{stats_dict['bbox_size_statistics']['min']:.1f}, "
              f"{stats_dict['bbox_size_statistics']['max']:.1f}] mm")
        print(f"  Scale factor range: [{stats_dict['scale_factor_statistics']['min']:.4f}, "
              f"{stats_dict['scale_factor_statistics']['max']:.4f}]")
        print(f"  Shape scale range: [{stats_dict['shape_scale_statistics']['min']:.2f}, "
              f"{stats_dict['shape_scale_statistics']['max']:.2f}]x")
        print(f"\n{'='*60}\n")

    def _visualize_sample(self, sample: Dict, save_path: str):
        """可视化样本"""
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))

        axes[0].imshow(sample['start_mask'], cmap='Blues', origin='lower')
        axes[0].set_title('Start (Scaled)')
        axes[0].axis('off')

        axes[1].imshow(sample['end_mask'], cmap='Greens', origin='lower')
        axes[1].set_title('End (Scaled)')
        axes[1].axis('off')

        axes[2].imshow(sample['swept_mask'], cmap='Reds', origin='lower')
        axes[2].set_title('Swept Area (Scaled)')
        axes[2].axis('off')

        # 叠加显示
        overlay = np.zeros((self.image_size, self.image_size, 3))
        overlay[:, :, 0] = sample['swept_mask']
        overlay[:, :, 1] = sample['start_mask'] * 0.5
        overlay[:, :, 2] = sample['end_mask'] * 0.5
        axes[3].imshow(overlay, origin='lower')
        axes[3].set_title('Overlay')
        axes[3].axis('off')

        info = f"Distance: {sample['distance']:.1f}mm, BBox: {sample['combined_bbox_size']:.1f}mm, Scale: {sample['scale_factor']:.3f}"
        plt.suptitle(info, fontsize=10)

        plt.tight_layout()
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close()


def main():
    """主程序"""
    generator = DynamicScalingGenerator(
        image_size=128,
        target_object_ratio=0.6
    )

    generator.generate_dataset(
        n_samples=20000,
        difficulty_distribution={
            'easy': 0.2,
            'medium': 0.5,
            'hard': 0.3
        },
        save_dir='dataset_ed6',
        visualize_every=100
    )


if __name__ == '__main__':
    main()
