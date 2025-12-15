"""
Dataset Generator for Swept Area Neural Network Training
使用 SAT + Ear Clipping 方法生成 swept area 的 ground truth

生成策略：
1. 固定使用一種物體形狀（L型）
2. 採樣多種不同的起點/終點姿態
3. 生成對應的 swept area binary mask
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
        self.vertices = vertices  # 區域座標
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
                # Fallback: 扇形三角化
                for i in range(1, len(vertices) - 1):
                    triangles.append(Triangle(vertices[0], vertices[i], vertices[i + 1]))
                break
        
        if len(vertices) == 3:
            triangles.append(Triangle(vertices[0], vertices[1], vertices[2]))
        
        return triangles
    
    def _is_ear(self, vertices: List[Tuple[float, float]], index: int) -> bool:
        """檢查是否為耳朵"""
        n = len(vertices)
        v_prev = vertices[(index - 1) % n]
        v_curr = vertices[index]
        v_next = vertices[(index + 1) % n]
        
        # 檢查三角形方向（逆時針）
        cross = (v_curr[0] - v_prev[0]) * (v_next[1] - v_prev[1]) - \
                (v_curr[1] - v_prev[1]) * (v_next[0] - v_prev[0])
        
        if cross <= 0:
            return False
        
        # 檢查是否有其他頂點在這個三角形內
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
        """檢查點是否在三角形內"""
        def sign(p1, p2, p3):
            return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
        
        d1 = sign(p, a, b)
        d2 = sign(p, b, c)
        d3 = sign(p, c, a)
        
        has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
        has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
        
        return not (has_neg and has_pos)
    
    def get_global_vertices(self) -> List[Tuple[float, float]]:
        """轉換到全域座標"""
        global_vertices = []
        cos_theta = math.cos(self.theta)
        sin_theta = math.sin(self.theta)
        
        for vx, vy in self.vertices:
            global_x = self.x + vx * cos_theta - vy * sin_theta
            global_y = self.y + vx * sin_theta + vy * cos_theta
            global_vertices.append((global_x, global_y))
        
        return global_vertices
    
    def set_config(self, config: Config):
        """設定姿態"""
        self.x = config.x
        self.y = config.y
        self.theta = config.theta


class SweptAreaGenerator:
    """Swept Area 生成器"""
    
    @staticmethod
    def interpolate_path(config0: Config, config1: Config, steps: int) -> List[Config]:
        """路徑插值"""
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
    
    @staticmethod
    def compute_swept_area_polygon(polygon: Polygon, config0: Config, config1: Config, 
                                   steps: int) -> List[Tuple[float, float]]:
        """計算 swept area 的所有頂點（點雲）"""
        path = SweptAreaGenerator.interpolate_path(config0, config1, steps)
        all_vertices = []
        
        for config in path:
            polygon.set_config(config)
            vertices = polygon.get_global_vertices()
            all_vertices.extend(vertices)
        
        return all_vertices


class DatasetGenerator:
    """資料集生成器"""
    
    def __init__(self, 
                 image_size: int = 128,
                 workspace_min: float = 0.0,
                 workspace_max: float = 700.0):
        """
        Args:
            image_size: 輸出圖像大小 (正方形)
            workspace_min: workspace 最小座標
            workspace_max: workspace 最大座標
        """
        self.image_size = image_size
        self.workspace_min = workspace_min
        self.workspace_max = workspace_max
        self.workspace_range = workspace_max - workspace_min
        
    def world_to_pixel(self, x: float, y: float) -> Tuple[int, int]:
        """世界座標 -> 像素座標"""
        # 將 workspace 範圍映射到 [0, image_size-1]
        px = int((x - self.workspace_min) / self.workspace_range * (self.image_size - 1))
        py = int((y - self.workspace_min) / self.workspace_range * (self.image_size - 1))
        
        # 限制在有效範圍內
        px = np.clip(px, 0, self.image_size - 1)
        py = np.clip(py, 0, self.image_size - 1)
        
        return px, py
    
    def polygon_to_mask(self, vertices: List[Tuple[float, float]]) -> np.ndarray:
        """將多邊形轉換為 binary mask"""
        mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        
        # 將頂點轉換為像素座標
        pixel_vertices = [self.world_to_pixel(x, y) for x, y in vertices]
        
        if len(pixel_vertices) < 3:
            return mask
        
        # 使用掃描線算法填充多邊形
        mask = self._fill_polygon(mask, pixel_vertices)
        
        return mask
    
    def _fill_polygon(self, mask: np.ndarray, vertices: List[Tuple[int, int]]) -> np.ndarray:
        """掃描線填充多邊形"""
        if len(vertices) < 3:
            return mask
        
        # 找出 y 的範圍
        ys = [v[1] for v in vertices]
        min_y = max(0, min(ys))
        max_y = min(self.image_size - 1, max(ys))
        
        # 對每條掃描線
        for y in range(min_y, max_y + 1):
            # 找出與這條掃描線的交點
            intersections = []
            n = len(vertices)
            
            for i in range(n):
                x1, y1 = vertices[i]
                x2, y2 = vertices[(i + 1) % n]
                
                # 檢查邊是否與掃描線相交
                if (y1 <= y < y2) or (y2 <= y < y1):
                    # 計算交點的 x 座標
                    if y2 != y1:
                        x = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                        intersections.append(int(x))
            
            # 排序交點
            intersections.sort()
            
            # 配對填充
            for i in range(0, len(intersections) - 1, 2):
                x_start = max(0, intersections[i])
                x_end = min(self.image_size - 1, intersections[i + 1])
                mask[y, x_start:x_end + 1] = 1
        
        return mask
    
    def generate_swept_area_mask(self, polygon: Polygon, config0: Config, config1: Config,
                                 interpolation_steps: int = 100) -> np.ndarray:
        """生成 swept area 的 binary mask"""
        # 初始化空白 mask
        mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        
        # 在運動路徑上的每個姿態都畫出物體
        path = SweptAreaGenerator.interpolate_path(config0, config1, interpolation_steps)
        
        for config in path:
            # 設置當前姿態
            polygon.set_config(config)
            vertices = polygon.get_global_vertices()
            
            # 將這個姿態的多邊形填充到 mask
            polygon_mask = self.polygon_to_mask(vertices)
            
            # 聯集：任何一個姿態覆蓋到的地方都算
            mask = np.maximum(mask, polygon_mask)
        
        return mask
    
    def sample_motion_parameters(self, motion_type: str) -> Tuple[Config, Config]:
        """採樣運動參數
        
        Args:
            motion_type: 'translation', 'rotation', 'small', 'large', 'random'
        
        Returns:
            (start_config, end_config)
        """
        # 起點：固定在 workspace 中心附近
        x0 = np.random.uniform(250, 450)
        y0 = np.random.uniform(200, 300)
        theta0 = np.random.uniform(0, 2 * np.pi)
        
        start_config = Config(x0, y0, theta0)
        
        # 終點：根據運動類型
        if motion_type == 'translation':
            # 純平移
            dx = np.random.uniform(-200, 200)
            dy = np.random.uniform(-150, 150)
            x1 = x0 + dx
            y1 = y0 + dy
            theta1 = theta0
            
        elif motion_type == 'rotation':
            # 純旋轉
            x1 = x0
            y1 = y0
            theta1 = theta0 + np.random.uniform(-np.pi, np.pi)
            
        elif motion_type == 'small':
            # 小幅運動
            dx = np.random.uniform(-50, 50)
            dy = np.random.uniform(-50, 50)
            dtheta = np.random.uniform(-np.pi/4, np.pi/4)
            x1 = x0 + dx
            y1 = y0 + dy
            theta1 = theta0 + dtheta
            
        elif motion_type == 'large':
            # 大幅運動
            dx = np.random.uniform(-300, 300)
            dy = np.random.uniform(-200, 200)
            dtheta = np.random.uniform(-np.pi, np.pi)
            x1 = x0 + dx
            y1 = y0 + dy
            theta1 = theta0 + dtheta
            
        else:  # random
            # 完全隨機
            x1 = np.random.uniform(100, 600)
            y1 = np.random.uniform(100, 400)
            theta1 = np.random.uniform(0, 2 * np.pi)
        
        # 確保終點在 workspace 內
        x1 = np.clip(x1, 100, 600)
        y1 = np.clip(y1, 100, 400)
        
        end_config = Config(x1, y1, theta1)
        
        return start_config, end_config
    
    def generate_single_sample(self, shape_vertices: List[Tuple[float, float]], 
                               motion_type: str,
                               interpolation_steps: int = 100) -> Dict:
        """生成單筆訓練樣本"""
        # 採樣運動參數
        start_config, end_config = self.sample_motion_parameters(motion_type)
        
        # 創建多邊形
        polygon = Polygon(0, 0, 0, shape_vertices)
        
        # 生成 swept area mask
        swept_mask = self.generate_swept_area_mask(
            polygon, start_config, end_config, interpolation_steps
        )
        
        # 生成起點和終點的 mask（用於輸入）
        polygon.set_config(start_config)
        start_vertices = polygon.get_global_vertices()
        start_mask = self.polygon_to_mask(start_vertices)
        
        polygon.set_config(end_config)
        end_vertices = polygon.get_global_vertices()
        end_mask = self.polygon_to_mask(end_vertices)
        
        return {
            'shape_vertices': np.array(shape_vertices),
            'start_pose': np.array([start_config.x, start_config.y, start_config.theta]),
            'end_pose': np.array([end_config.x, end_config.y, end_config.theta]),
            'start_mask': start_mask,
            'end_mask': end_mask,
            'swept_mask': swept_mask,
            'motion_type': motion_type,
            'interpolation_steps': interpolation_steps
        }
    
    def generate_dataset(self, 
                        shape_vertices: List[Tuple[float, float]],
                        n_samples: int = 1000,
                        motion_distribution: Dict[str, float] = None,
                        interpolation_steps: int = 100,
                        save_dir: str = 'dataset',
                        visualize_every: int = 100) -> None:
        """生成完整資料集
        
        Args:
            shape_vertices: 物體形狀頂點（區域座標）
            n_samples: 樣本數量
            motion_distribution: 運動類型分布 {'translation': 0.2, 'rotation': 0.2, ...}
            interpolation_steps: 插值步數
            save_dir: 儲存目錄
            visualize_every: 每幾筆視覺化一次
        """
        if motion_distribution is None:
            motion_distribution = {
                'translation': 0.2,
                'rotation': 0.2,
                'small': 0.2,
                'large': 0.2,
                'random': 0.2
            }
        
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
            'motion_distribution': motion_distribution,
            'interpolation_steps': interpolation_steps,
            'shape_vertices': [list(v) for v in shape_vertices]
        }
        
        with open(f'{save_dir}/config.json', 'w') as f:
            json.dump(config, f, indent=2)
        
        # 生成樣本
        motion_types = list(motion_distribution.keys())
        motion_probs = list(motion_distribution.values())
        
        print(f"開始生成 {n_samples} 筆資料...")
        print(f"圖像大小: {self.image_size}x{self.image_size}")
        print(f"插值步數: {interpolation_steps}")
        print(f"運動分布: {motion_distribution}")
        
        for i in tqdm(range(n_samples)):
            # 隨機選擇運動類型
            motion_type = np.random.choice(motion_types, p=motion_probs)
            
            # 生成樣本
            sample = self.generate_single_sample(
                shape_vertices, motion_type, interpolation_steps
            )
            
            # 儲存樣本
            np.savez_compressed(
                f'{save_dir}/samples/sample_{i:06d}.npz',
                **sample
            )
            
            # 視覺化
            if (i + 1) % visualize_every == 0:
                self.visualize_sample(sample, f'{save_dir}/visualizations/sample_{i:06d}.png')
        
        print(f"\n✓ 資料集生成完成！")
        print(f"  儲存位置: {save_dir}/")
        print(f"  樣本數量: {n_samples}")
        print(f"  總大小: ~{self._estimate_size(save_dir)} MB")
    
    def visualize_sample(self, sample: Dict, save_path: str = None):
        """視覺化單筆樣本"""
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        
        # 起點 mask
        axes[0].imshow(sample['start_mask'], cmap='Blues', origin='lower')
        axes[0].set_title('Start Pose')
        axes[0].axis('off')
        
        # 終點 mask
        axes[1].imshow(sample['end_mask'], cmap='Greens', origin='lower')
        axes[1].set_title('End Pose')
        axes[1].axis('off')
        
        # Swept area
        axes[2].imshow(sample['swept_mask'], cmap='Reds', origin='lower')
        axes[2].set_title('Swept Area (GT)')
        axes[2].axis('off')
        
        # 疊加顯示
        overlay = np.zeros((self.image_size, self.image_size, 3))
        overlay[:, :, 0] = sample['start_mask'] * 0.5  # 紅色：起點
        overlay[:, :, 1] = sample['end_mask'] * 0.5    # 綠色：終點
        overlay[:, :, 2] = sample['swept_mask'] * 0.3  # 藍色：swept area
        axes[3].imshow(overlay, origin='lower')
        axes[3].set_title('Overlay')
        axes[3].axis('off')
        
        # 添加資訊
        motion_info = f"Motion: {sample['motion_type']}\n"
        start_pose = sample['start_pose']
        end_pose = sample['end_pose']
        motion_info += f"Start: ({start_pose[0]:.1f}, {start_pose[1]:.1f}, {start_pose[2]:.2f})\n"
        motion_info += f"End: ({end_pose[0]:.1f}, {end_pose[1]:.1f}, {end_pose[2]:.2f})\n"
        delta = end_pose - start_pose
        motion_info += f"Δ: ({delta[0]:.1f}, {delta[1]:.1f}, {delta[2]:.2f})"
        
        fig.suptitle(motion_info, fontsize=10, family='monospace')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    def _estimate_size(self, directory: str) -> float:
        """估算目錄大小（MB）"""
        total_size = 0
        for dirpath, dirnames, filenames in os.walk(directory):
            for filename in filenames:
                filepath = os.path.join(dirpath, filename)
                total_size += os.path.getsize(filepath)
        return total_size / (1024 * 1024)


def main():
    """主程式"""
    # L型物體（與你的 pygame 程式一致）
    L_SHAPE_VERTICES = [
        (-30, -30),  # 左下
        (-30, 10),   # 左上
        (10, 10),    # 右上內角
        (10, 30),    # 右上外角
        (30, 30),    # 右上
        (30, -30)    # 右下
    ]
    
    # 創建生成器
    generator = DatasetGenerator(
        image_size=128,
        workspace_min=0.0,
        workspace_max=700.0
    )
    
    # 生成小規模測試集（100 筆）
    print("=" * 60)
    print("測試集生成（100 筆）")
    print("=" * 60)
    generator.generate_dataset(
        shape_vertices=L_SHAPE_VERTICES,
        n_samples=15000,
        interpolation_steps=100,
        save_dir='dataset_test_100',
        visualize_every=10
    )
    
    print("\n" + "=" * 60)
    print("如果測試集看起來正常，可以生成更大的資料集：")
    print("  1,000 筆：修改 n_samples=1000")
    print("  20,000 筆：修改 n_samples=20000")
    print("=" * 60)


if __name__ == '__main__':
    main()