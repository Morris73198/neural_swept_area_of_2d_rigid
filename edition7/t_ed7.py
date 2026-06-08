"""
Model Generalization Test - Edition 7
測試神經網路模型對新形狀和新運動的泛化能力

Edition 7 特點：
⭐ 動態縮放架構 - 物體總是占據圖像的固定比例（來自 Ed5）
⭐ Motion 融合在開頭 - broadcast + concat（來自 Ed1）
⭐ 沒有 motion_fc 層 - 更少參數
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict
import math
from dataclasses import dataclass
import os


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
                             interpolation_steps: int = 150,
                             use_dynamic_scaling: bool = False,
                             dynamic_scaling_helper: 'DynamicScalingHelper' = None) -> Dict:
        """生成 Ground Truth"""

        polygon = Polygon(0, 0, 0, shape_vertices)

        # 使用動態縮放（Edition 7）
        if use_dynamic_scaling and dynamic_scaling_helper:
            polygon.set_config(start_config)
            start_vertices = polygon.get_global_vertices()

            polygon.set_config(end_config)
            end_vertices = polygon.get_global_vertices()

            combined_bbox = dynamic_scaling_helper.compute_combined_bbox(start_vertices, end_vertices)
            scale_factor = dynamic_scaling_helper.compute_scale_factor(combined_bbox)
            center_x = combined_bbox['center_x']
            center_y = combined_bbox['center_y']

            start_mask = dynamic_scaling_helper.polygon_to_mask(
                start_vertices, center_x, center_y, scale_factor
            )
            end_mask = dynamic_scaling_helper.polygon_to_mask(
                end_vertices, center_x, center_y, scale_factor
            )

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
                'start_config': start_config,
                'end_config': end_config,
                'scaling_info': {
                    'bbox': combined_bbox,
                    'scale_factor': scale_factor,
                    'center_x': center_x,
                    'center_y': center_y
                }
            }

        # 原始固定坐標系統方法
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
            'swept_mask': swept_mask,
            'start_config': start_config,
            'end_config': end_config,
            'start_vertices': start_vertices,
            'end_vertices': end_vertices
        }


class DynamicScalingHelper:
    """
    Edition 7 核心：動態縮放輔助類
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
    """模型測試器 - Edition 7 (Dynamic Scaling + Early Motion Fusion)"""

    def __init__(self, model_path: str, device: str = 'cpu'):
        self.device = device
        self.scaling_helper = DynamicScalingHelper(image_size=128, target_object_ratio=0.6)

        # 載入模型
        print(f"Loading Edition 7 model from {model_path}...")
        from train_swept_area_net_ed7 import SimpleUNetEd7

        self.model = SimpleUNetEd7(in_channels=2).to(device)
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        print(f"Model loaded successfully!")
        print(f"  Edition: {checkpoint.get('edition', 'N/A')}")
        print(f"  Validation IoU: {checkpoint.get('val_iou', 'N/A'):.4f}")

        # Warmup
        print("Warming up model...")
        dummy_input = torch.randn(1, 2, 128, 128).to(device)
        dummy_motion = torch.randn(1, 3).to(device)
        with torch.no_grad():
            _ = self.model(dummy_input, dummy_motion)
        print("Model warmup completed")

    def predict(self, shape_vertices: List[Tuple[float, float]],
                start_config: Config,
                end_config: Config) -> Tuple[np.ndarray, Dict]:
        """
        使用模型預測 swept area - Edition 7 Dynamic Scaling + Early Motion Fusion
        """
        # 1. 獲取全局頂點
        polygon = Polygon(0, 0, 0, shape_vertices)

        polygon.set_config(start_config)
        start_vertices = polygon.get_global_vertices()

        polygon.set_config(end_config)
        end_vertices = polygon.get_global_vertices()

        # 2. 計算聯合 bounding box
        combined_bbox = self.scaling_helper.compute_combined_bbox(start_vertices, end_vertices)

        # 3. 計算動態縮放因子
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
            'bbox_size': bbox_size
        }

        return prediction, debug_info

    def calculate_iou(self, pred: np.ndarray, target: np.ndarray, threshold: float = 0.5) -> float:
        """計算 IoU"""
        pred_binary = (pred > threshold).astype(np.float32)
        target_binary = target.astype(np.float32)

        intersection = (pred_binary * target_binary).sum()
        union = pred_binary.sum() + target_binary.sum() - intersection

        iou = (intersection + 1e-6) / (union + 1e-6)
        return iou

    def calculate_metrics(self, pred: np.ndarray, target: np.ndarray, threshold: float = 0.5) -> Dict:
        """計算詳細指標"""
        pred_binary = (pred > threshold).astype(np.float32)
        target_binary = target.astype(np.float32)

        # IoU
        intersection = (pred_binary * target_binary).sum()
        union = pred_binary.sum() + target_binary.sum() - intersection
        iou = (intersection + 1e-6) / (union + 1e-6)

        # Precision & Recall
        tp = intersection
        fp = pred_binary.sum() - intersection
        fn = target_binary.sum() - intersection

        precision = (tp + 1e-6) / (tp + fp + 1e-6)
        recall = (tp + 1e-6) / (tp + fn + 1e-6)

        # F1 Score
        f1 = 2 * (precision * recall) / (precision + recall + 1e-6)

        # Pixel Accuracy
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


class GeneralizationTester:
    """泛化能力測試器 - Edition 7"""

    def __init__(self, model_path: str, device: str = 'cpu', workspace_max: float = 700.0):
        self.gt_generator = GroundTruthGenerator(
            image_size=128,
            workspace_min=0.0,
            workspace_max=workspace_max
        )
        self.model_tester = ModelTester(model_path, device)
        self.dynamic_scaling_helper = self.model_tester.scaling_helper

    def test_single_case(self,
                        shape_vertices: List[Tuple[float, float]],
                        start_config: Config,
                        end_config: Config,
                        shape_name: str = "Custom",
                        save_path: str = None) -> Dict:
        """測試單個案例"""

        print(f"\n{'='*60}")
        print(f"Testing: {shape_name} (Edition 7)")
        print(f"Start: ({start_config.x:.1f}, {start_config.y:.1f}, {start_config.theta:.2f})")
        print(f"End:   ({end_config.x:.1f}, {end_config.y:.1f}, {end_config.theta:.2f})")
        print(f"{'='*60}")

        # 1. 生成 Ground Truth (用於對比) - Edition 7 使用動態縮放
        print("Step 1: Generating Ground Truth (Dynamic Scaling)...")
        import time

        gt_start_time = time.time()
        gt_data = self.gt_generator.generate_ground_truth(
            shape_vertices, start_config, end_config, interpolation_steps=150,
            use_dynamic_scaling=True,
            dynamic_scaling_helper=self.dynamic_scaling_helper
        )
        gt_time = time.time() - gt_start_time

        # 2. 模型預測（使用動態縮放 + Early Motion Fusion）
        print("Step 2: Model Prediction (Edition 7 - Dynamic Scaling + Early Motion Fusion)...")
        nn_start_time = time.time()
        prediction, debug_info = self.model_tester.predict(
            shape_vertices, start_config, end_config
        )
        nn_time = time.time() - nn_start_time

        print(f"  Debug Info:")
        print(f"    BBox size: {debug_info['bbox_size']:.1f} mm")
        print(f"    Scale factor: {debug_info['scale_factor']:.4f}")

        # 3. 計算指標
        print("Step 3: Computing Metrics...")
        metrics = self.model_tester.calculate_metrics(prediction, gt_data['swept_mask'])

        # 記錄時間
        metrics['gt_time_ms'] = gt_time * 1000
        metrics['nn_time_ms'] = nn_time * 1000
        metrics['speedup'] = gt_time / nn_time if nn_time > 0 else 0

        # 4. 視覺化
        if save_path:
            print(f"Step 4: Saving Visualization to {save_path}...")
            self._visualize(gt_data, prediction, metrics, shape_name, debug_info, save_path)

        # 5. 輸出結果
        print(f"\n{'-'*60}")
        print(f"Results for {shape_name}:")
        print(f"  IoU:                {metrics['iou']:.4f}")
        print(f"  Precision:          {metrics['precision']:.4f}")
        print(f"  Recall:             {metrics['recall']:.4f}")
        print(f"  F1 Score:           {metrics['f1']:.4f}")
        print(f"  Pixel Accuracy:     {metrics['accuracy']:.4f}")
        print(f"  False Negative Rate:{metrics['false_negative_rate']:.4f}")
        print(f"\n  Performance:")
        print(f"  Ground Truth Time:  {metrics['gt_time_ms']:.2f} ms")
        print(f"  Neural Network Time:{metrics['nn_time_ms']:.2f} ms")
        print(f"  Speedup:            {metrics['speedup']:.1f}x")
        print(f"{'-'*60}\n")

        return {
            'shape_name': shape_name,
            'metrics': metrics,
            'gt_data': gt_data,
            'prediction': prediction,
            'debug_info': debug_info
        }

    def _visualize(self, gt_data: Dict, prediction: np.ndarray,
                   metrics: Dict, shape_name: str, debug_info: Dict, save_path: str):
        """視覺化對比"""

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        # 第一行
        axes[0, 0].imshow(gt_data['start_mask'], cmap='Blues', origin='upper')
        axes[0, 0].set_title('Start Pose (Dynamic Scale)', fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')

        axes[0, 1].imshow(gt_data['end_mask'], cmap='Greens', origin='upper')
        axes[0, 1].set_title('End Pose (Dynamic Scale)', fontsize=12, fontweight='bold')
        axes[0, 1].axis('off')

        axes[0, 2].imshow(gt_data['swept_mask'], cmap='Reds', origin='upper')
        axes[0, 2].set_title('Ground Truth\n(Dynamic Scale)', fontsize=12, fontweight='bold')
        axes[0, 2].axis('off')

        # 第二行
        im1 = axes[1, 0].imshow(prediction, cmap='hot', origin='upper', vmin=0, vmax=1)
        axes[1, 0].set_title('Model Prediction\n(Dynamic Scale)', fontsize=12, fontweight='bold')
        axes[1, 0].axis('off')
        plt.colorbar(im1, ax=axes[1, 0], fraction=0.046, pad=0.04)

        pred_binary = (prediction > 0.5).astype(np.float32)
        axes[1, 1].imshow(pred_binary, cmap='Reds', origin='upper')
        axes[1, 1].set_title(f'Model Prediction\n(Threshold=0.5)', fontsize=12, fontweight='bold')
        axes[1, 1].axis('off')

        # 差異圖 - 使用更鮮明的顏色
        diff = np.zeros((128, 128, 3))
        gt_binary = gt_data['swept_mask'].astype(np.float32)

        # TN（真陰性）：淺橘色 (1, 0.88, 0.76) - 背景，接近白色的橘色
        tn_mask = (1 - pred_binary) * (1 - gt_binary)
        diff[..., 0] = tn_mask * 1.0   # 紅色通道
        diff[..., 1] = tn_mask * 0.88  # 綠色通道
        diff[..., 2] = tn_mask * 0.76  # 藍色通道

        # TP（真陽性）：白色 (1, 1, 1)
        tp_mask = pred_binary * gt_binary
        diff[..., 0] = np.maximum(diff[..., 0], tp_mask)  # 紅色通道
        diff[..., 1] = np.maximum(diff[..., 1], tp_mask)  # 綠色通道
        diff[..., 2] = np.maximum(diff[..., 2], tp_mask)  # 藍色通道

        # FP（假陽性）：紅色 (1, 0, 0) - 過度預測，鮮艷
        fp_mask = pred_binary * (1 - gt_binary)
        diff[..., 0] = np.maximum(diff[..., 0], fp_mask)  # 紅色通道

        # FN（假陰性）：青色 (0, 1, 1) - 漏檢，鮮艷且與紅色對比強
        fn_mask = (1 - pred_binary) * gt_binary
        diff[..., 1] = np.maximum(diff[..., 1], fn_mask)  # 綠色通道
        diff[..., 2] = np.maximum(diff[..., 2], fn_mask)  # 藍色通道

        axes[1, 2].imshow(diff, origin='upper')
        axes[1, 2].set_title('Difference Map\n(White=TP, Red=FP, Cyan=FN, Orange=TN)',
                            fontsize=12, fontweight='bold')
        axes[1, 2].axis('off')

        # 標題
        delta = gt_data['end_config'].__dict__
        start = gt_data['start_config'].__dict__
        info = f"Shape: {shape_name} (Edition 7 - Dynamic Scaling + Early Motion Fusion) | "
        info += f"Motion: dx={delta['x']-start['x']:.1f}, dy={delta['y']-start['y']:.1f}, "
        info += f"dtheta={np.degrees(delta['theta']-start['theta']):.1f} deg\n"
        info += f"BBox Size: {debug_info['bbox_size']:.1f}mm, Scale Factor: {debug_info['scale_factor']:.4f} | "
        info += f"IoU: {metrics['iou']:.4f} | "
        info += f"Precision: {metrics['precision']:.4f} | "
        info += f"Recall: {metrics['recall']:.4f} | "
        info += f"F1: {metrics['f1']:.4f}"

        fig.suptitle(info, fontsize=10, family='monospace', y=0.98)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"  Visualization saved to {save_path}")


def main():
    """主測試程式"""

    print("\n" + "="*60)
    print("Model Generalization Test - Edition 7")
    print("Dynamic Scaling + Early Motion Fusion")
    print("="*60)

    # 配置
    MODEL_PATH = 'best_model_ed7.pth'
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    WORKSPACE_MAX = 700.0
    OUTPUT_DIR = 'generalization_test_results_ed7'

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 初始化測試器
    tester = GeneralizationTester(MODEL_PATH, DEVICE, WORKSPACE_MAX)

    # ==================== 測試案例 ====================

    # 案例 1: L-Shape (Test Case 1 - 564mm motion)
    print("\n" + ">"*30)
    print("Test Case 1: L-Shape (Large Motion - 564mm)")
    print(">"*30)

    L_shape = [
        (-53.17, 81.17), (-70.17, -47.83), (94.83, -63.83),
        (90.83, -30.83), (-29.17, -12.83), (-33.17, -74.17)
    ]

    result1 = tester.test_single_case(
        shape_vertices=L_shape,
        start_config=Config(134, 101, np.radians(27.7)),
        end_config=Config(514, 517, np.radians(-113.1)),
        shape_name="L-Shape (564mm)",
        save_path=f'{OUTPUT_DIR}/test_01_L_shape_564mm.png'
    )

    # 案例 2: L-Shape with Extreme Motion
    print("\n" + ">"*30)
    print("Test Case 2: L-Shape with Extreme Motion")
    print(">"*30)

    result2 = tester.test_single_case(
        shape_vertices=L_shape,
        start_config=Config(200, 200, 0),
        end_config=Config(500, 400, np.pi),
        shape_name="L-Shape (Extreme Motion)",
        save_path=f'{OUTPUT_DIR}/test_02_L_shape_extreme.png'
    )

    # 案例 3: Hexagon (Unseen Shape)
    print("\n" + ">"*30)
    print("Test Case 3: Hexagon (Unseen Shape)")
    print(">"*30)

    hexagon = []
    for i in range(6):
        angle = i * np.pi / 3
        x = 35 * np.cos(angle)
        y = 35 * np.sin(angle)
        hexagon.append((x, y))

    result3 = tester.test_single_case(
        shape_vertices=hexagon,
        start_config=Config(300, 250, 0),
        end_config=Config(400, 350, np.pi/3),
        shape_name="Hexagon (Unseen)",
        save_path=f'{OUTPUT_DIR}/test_03_hexagon_unseen.png'
    )

    # 案例 4: Asymmetric Polygon
    print("\n" + ">"*30)
    print("Test Case 4: Asymmetric Polygon (Unseen)")
    print(">"*30)

    asymmetric = [
        (-40, -20), (-30, 20), (10, 30),
        (35, 15), (30, -10), (5, -25)
    ]

    result4 = tester.test_single_case(
        shape_vertices=asymmetric,
        start_config=Config(250, 250, np.pi/6),
        end_config=Config(450, 300, -np.pi/4),
        shape_name="Asymmetric (Unseen)",
        save_path=f'{OUTPUT_DIR}/test_04_asymmetric_unseen.png'
    )

    # 案例 5: Very Thin Rectangle
    print("\n" + ">"*30)
    print("Test Case 5: Very Thin Rectangle")
    print(">"*30)

    thin_rect = [
        (-50, -5), (-50, 5), (50, 5), (50, -5)
    ]

    result5 = tester.test_single_case(
        shape_vertices=thin_rect,
        start_config=Config(350, 250, 0),
        end_config=Config(350, 350, np.pi/2),
        shape_name="Thin Rectangle",
        save_path=f'{OUTPUT_DIR}/test_05_thin_rect.png'
    )

    # ==================== 匯總結果 ====================

    results = [result1, result2, result3, result4, result5]

    print("\n" + "="*60)
    print("SUMMARY - Edition 7 (Dynamic Scaling + Early Motion Fusion)")
    print("="*60)

    summary_data = []
    for r in results:
        summary_data.append({
            'name': r['shape_name'],
            'iou': r['metrics']['iou'],
            'precision': r['metrics']['precision'],
            'recall': r['metrics']['recall'],
            'fnr': r['metrics']['false_negative_rate'],
            'gt_time': r['metrics']['gt_time_ms'],
            'nn_time': r['metrics']['nn_time_ms'],
            'speedup': r['metrics']['speedup']
        })

    # 輸出表格
    print(f"\n{'Shape':<25} {'IoU':<8} {'Prec':<8} {'Recall':<8} {'FNR':<8} {'GT(ms)':<9} {'NN(ms)':<9} {'Speedup':<8}")
    print("-"*90)
    for data in summary_data:
        print(f"{data['name']:<25} {data['iou']:<8.4f} {data['precision']:<8.4f} "
              f"{data['recall']:<8.4f} {data['fnr']:<8.4f} {data['gt_time']:<9.2f} "
              f"{data['nn_time']:<9.2f} {data['speedup']:<8.1f}x")

    # 平均指標
    avg_iou = np.mean([d['iou'] for d in summary_data])
    avg_precision = np.mean([d['precision'] for d in summary_data])
    avg_recall = np.mean([d['recall'] for d in summary_data])
    avg_fnr = np.mean([d['fnr'] for d in summary_data])
    avg_gt_time = np.mean([d['gt_time'] for d in summary_data])
    avg_nn_time = np.mean([d['nn_time'] for d in summary_data])
    avg_speedup = np.mean([d['speedup'] for d in summary_data])

    print("-"*90)
    print(f"{'AVERAGE':<25} {avg_iou:<8.4f} {avg_precision:<8.4f} "
          f"{avg_recall:<8.4f} {avg_fnr:<8.4f} {avg_gt_time:<9.2f} "
          f"{avg_nn_time:<9.2f} {avg_speedup:<8.1f}x")

    print("\n" + "="*60)
    print(f"All test results saved to: {OUTPUT_DIR}/")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()
