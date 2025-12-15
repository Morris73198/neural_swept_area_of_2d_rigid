"""
Improved Dataset Generator for Swept Area Neural Network
改進版數據生成器 - 解決泛化問題

主要改進：
1. ✅ 更均勻的距離分布 (0-700，分層採樣)
2. ✅ 動態插值步數（根據距離調整）
3. ✅ 數據增強（隨機平移）
4. ✅ 更大的正規化範圍 (500 instead of 350)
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


class ImprovedDatasetGenerator:
    """改進版數據生成器"""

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

    def sample_motion_parameters_improved(self,
                                         apply_augmentation: bool = True) -> Tuple[Config, Config, str]:
        """
        改進的運動參數採樣

        Returns:
            (start_config, end_config, distance_category)
        """
        # 起點：在 workspace 中隨機採樣（數據增強）
        if apply_augmentation:
            x0 = np.random.uniform(150, 550)
            y0 = np.random.uniform(150, 400)
        else:
            # 訓練初期，使用更集中的分布
            x0 = np.random.uniform(250, 450)
            y0 = np.random.uniform(200, 300)

        theta0 = np.random.uniform(0, 2 * np.pi)
        start_config = Config(x0, y0, theta0)

        # ⭐ 改進1：分層距離採樣（更均勻）
        distance_category = np.random.choice([
            'very_short',  # 0-100
            'short',       # 100-200
            'medium',      # 200-350
            'long',        # 350-500
            'very_long'    # 500-650
        ], p=[0.15, 0.25, 0.30, 0.20, 0.10])  # 加權採樣

        # 根據類別採樣距離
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

        # 隨機方向
        direction_angle = np.random.uniform(0, 2 * np.pi)
        dx = distance * np.cos(direction_angle)
        dy = distance * np.sin(direction_angle)

        # 計算終點
        x1 = x0 + dx
        y1 = y0 + dy
        theta1 = theta0 + np.random.uniform(-np.pi, np.pi)

        # 確保在 workspace 內
        x1 = np.clip(x1, 100, 600)
        y1 = np.clip(y1, 100, 500)

        end_config = Config(x1, y1, theta1)

        return start_config, end_config, distance_category

    def calculate_dynamic_interpolation_steps(self,
                                             start_config: Config,
                                             end_config: Config) -> int:
        """
        ⭐ 改進2：動態插值步數
        根據運動距離動態調整步數，確保軌跡密度一致
        """
        dx = end_config.x - start_config.x
        dy = end_config.y - start_config.y
        distance = np.sqrt(dx**2 + dy**2)

        # 每 3 個單位一步，最少 50 步
        steps = max(50, int(distance / 3))

        # 限制最大步數避免過慢
        steps = min(steps, 300)

        return steps

    def generate_single_sample(self,
                              shape_vertices: List[Tuple[float, float]],
                              apply_augmentation: bool = True) -> Dict:
        """生成單個訓練樣本"""

        # 採樣運動參數
        start_config, end_config, distance_category = \
            self.sample_motion_parameters_improved(apply_augmentation)

        # ⭐ 動態插值步數
        interpolation_steps = self.calculate_dynamic_interpolation_steps(
            start_config, end_config
        )

        # 創建多邊形
        polygon = Polygon(0, 0, 0, shape_vertices)

        # 生成 swept area
        swept_mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        path = self.interpolate_path(start_config, end_config, interpolation_steps)

        for config in path:
            polygon.set_config(config)
            vertices = polygon.get_global_vertices()
            polygon_mask = self.polygon_to_mask(vertices)
            swept_mask = np.maximum(swept_mask, polygon_mask)

        # 生成起點和終點 mask
        polygon.set_config(start_config)
        start_vertices = polygon.get_global_vertices()
        start_mask = self.polygon_to_mask(start_vertices)

        polygon.set_config(end_config)
        end_vertices = polygon.get_global_vertices()
        end_mask = self.polygon_to_mask(end_vertices)

        # ⭐ 正規化位置到 0-1 範圍（通用化處理）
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

        return {
            'start_pose': start_pose_normalized,  # ← 已正規化到 0-1
            'end_pose': end_pose_normalized,      # ← 已正規化到 0-1
            'start_mask': start_mask,
            'end_mask': end_mask,
            'swept_mask': swept_mask,
            'distance_category': distance_category,
            'interpolation_steps': interpolation_steps
        }

    def generate_dataset(self,
                        shape_vertices: List[Tuple[float, float]],
                        n_samples: int = 1000,
                        save_dir: str = 'dataset_improved',
                        visualize_every: int = 100,
                        apply_augmentation: bool = True) -> None:
        """生成完整資料集"""

        # 創建儲存目錄
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(f'{save_dir}/samples', exist_ok=True)
        os.makedirs(f'{save_dir}/visualizations', exist_ok=True)

        # 儲存配置
        config = {
            'image_size': self.image_size,
            'workspace_min': self.workspace_min,
            'workspace_max': self.workspace_max,
            'n_samples': n_samples,
            'pose_normalization': {
                'method': 'relative_0_to_1',
                'x_range': [0, 1],  # x / workspace_max
                'y_range': [0, 1],  # y / workspace_max
                'theta_range': [0, 1],  # theta / (2*pi)
                'note': 'All poses normalized to 0-1 range for generalization'
            },
            'improvements': [
                'stratified_distance_sampling',
                'dynamic_interpolation_steps',
                'position_augmentation',
                'relative_position_normalization'
            ],
            'shape_vertices': [list(v) for v in shape_vertices]
        }

        with open(f'{save_dir}/config.json', 'w') as f:
            json.dump(config, f, indent=2)

        # 統計
        distance_stats = {
            'very_short': 0,
            'short': 0,
            'medium': 0,
            'long': 0,
            'very_long': 0
        }

        print(f"開始生成 {n_samples} 筆改進版訓練數據...")
        print(f"圖像大小: {self.image_size}x{self.image_size}")
        print(f"動態插值: 根據距離自動調整 (50-300 步)")
        print(f"位置正規化: 0-1 相對範圍（通用化處理）")
        print(f"  • x, y → [0, 1] (除以 workspace_max)")
        print(f"  • theta → [0, 1] (除以 2π)")
        print(f"數據增強: {'開啟' if apply_augmentation else '關閉'}")

        for i in tqdm(range(n_samples)):
            # 生成樣本
            sample = self.generate_single_sample(shape_vertices, apply_augmentation)

            # 統計
            distance_stats[sample['distance_category']] += 1

            # 儲存樣本
            np.savez_compressed(
                f'{save_dir}/samples/sample_{i:06d}.npz',
                **{k: v for k, v in sample.items() if k != 'distance_category'}
            )

            # 視覺化
            if (i + 1) % visualize_every == 0:
                self.visualize_sample(
                    sample,
                    save_path=f'{save_dir}/visualizations/sample_{i:06d}.png'
                )

        # 輸出統計
        print("\n" + "="*60)
        print("數據生成完成！")
        print("="*60)
        print("\n距離分布統計：")
        for category, count in distance_stats.items():
            percentage = count / n_samples * 100
            print(f"  {category:12s}: {count:5d} ({percentage:5.1f}%)")
        print("\n" + "="*60)
        print(f"數據已保存到: {save_dir}/")
        print("="*60)

    def visualize_sample(self, sample: Dict, save_path: str = None):
        """視覺化單個樣本"""
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))

        axes[0].imshow(sample['start_mask'], cmap='Blues', origin='lower')
        axes[0].set_title('Start Mask')
        axes[0].axis('off')

        axes[1].imshow(sample['end_mask'], cmap='Greens', origin='lower')
        axes[1].set_title('End Mask')
        axes[1].axis('off')

        axes[2].imshow(sample['swept_mask'], cmap='Reds', origin='lower')
        axes[2].set_title('Swept Area (Ground Truth)')
        axes[2].axis('off')

        start_pose = sample['start_pose']
        end_pose = sample['end_pose']
        delta = end_pose - start_pose
        distance = np.sqrt(delta[0]**2 + delta[1]**2)

        info = f"Distance: {distance:.1f} | "
        info += f"Δ({delta[0]:.1f}, {delta[1]:.1f}, {delta[2]:.2f}) | "
        info += f"Steps: {sample.get('interpolation_steps', 'N/A')}"

        fig.suptitle(info, fontsize=10, family='monospace')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            plt.close()
        else:
            plt.show()


def main():
    """主程式"""
    # L型物體
    L_SHAPE_VERTICES = [
        (-30, -30), (-30, 10), (10, 10),
        (10, 30), (30, 30), (30, -30)
    ]

    # 創建改進版生成器
    generator = ImprovedDatasetGenerator(
        image_size=128,
        workspace_min=0.0,
        workspace_max=700.0
    )

    # 生成改進版訓練集
    print("\n" + "="*60)
    print("改進版數據集生成")
    print("="*60)
    print("\n主要改進：")
    print("  1. ✅ 分層距離採樣（0-650，更均勻）")
    print("  2. ✅ 動態插值步數（50-300步，根據距離調整）")
    print("  3. ✅ 位置數據增強（隨機起點位置）")
    print("  4. ✅ 位置正規化到 0-1（通用化，適用任意 workspace）")
    print("\n" + "="*60)

    generator.generate_dataset(
        shape_vertices=L_SHAPE_VERTICES,
        n_samples=15000,  # 建議至少 15000 筆
        save_dir='dataset_improved',
        visualize_every=500,
        apply_augmentation=True
    )

    print("\n下一步：")
    print("  1. 使用改進版訓練腳本訓練模型（使用 train_improved.py）")
    print("  2. 訓練時不需要額外正規化（已經是 0-1）")
    print("  3. 推理時記得正規化輸入：delta / workspace_max")
    print("  4. 期待大幅提升遠距離泛化能力！")


if __name__ == '__main__':
    main()