#!/usr/bin/env python3
"""
神經網絡 vs SAT 碰撞檢測速度測試

比較:
1. SAT (Separating Axis Theorem) - 逐點插值碰撞檢測
2. Neural Network (Edition 5) - 一次預測 swept area 後檢測碰撞
"""

import torch
import torch.nn as nn
import numpy as np
import math
import time
from typing import List, Tuple, Dict
from dataclasses import dataclass


# ============================================================================
# 基礎類別
# ============================================================================

@dataclass
class Config:
    x: float
    y: float
    theta: float


class Polygon:
    def __init__(self, x: float, y: float, theta: float, vertices: List[Tuple[float, float]]):
        self.x = x
        self.y = y
        self.theta = theta
        self.vertices = vertices

    def set_config(self, config: Config):
        self.x = config.x
        self.y = config.y
        self.theta = config.theta

    def get_global_vertices(self) -> List[Tuple[float, float]]:
        cos_theta = math.cos(self.theta)
        sin_theta = math.sin(self.theta)
        global_vertices = []
        for vx, vy in self.vertices:
            gx = self.x + vx * cos_theta - vy * sin_theta
            gy = self.y + vx * sin_theta + vy * cos_theta
            global_vertices.append((gx, gy))
        return global_vertices


# ============================================================================
# SAT 碰撞檢測器
# ============================================================================

class CollisionDetectorSAT:
    """SAT (Separating Axis Theorem) 碰撞檢測"""

    @staticmethod
    def get_axes(vertices: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        axes = []
        n = len(vertices)
        for i in range(n):
            x1, y1 = vertices[i]
            x2, y2 = vertices[(i + 1) % n]
            edge_x = x2 - x1
            edge_y = y2 - y1
            length = math.sqrt(edge_x**2 + edge_y**2)
            if length > 0:
                axes.append((-edge_y / length, edge_x / length))
        return axes

    @staticmethod
    def project(vertices: List[Tuple[float, float]], axis: Tuple[float, float]) -> Tuple[float, float]:
        ax, ay = axis
        projections = [v[0] * ax + v[1] * ay for v in vertices]
        return min(projections), max(projections)

    def check_collision(self, poly1: Polygon, poly2: Polygon, safety_margin: float = 0.0) -> bool:
        vertices1 = poly1.get_global_vertices()
        vertices2 = poly2.get_global_vertices()

        axes = self.get_axes(vertices1) + self.get_axes(vertices2)

        for axis in axes:
            min1, max1 = self.project(vertices1, axis)
            min2, max2 = self.project(vertices2, axis)

            min1 -= safety_margin
            max1 += safety_margin

            if max1 < min2 or max2 < min1:
                return False

        return True

    def check_path_collision(self, robot_vertices: List[Tuple[float, float]],
                            start: Config, end: Config,
                            obstacles: List[Polygon],
                            interpolation_steps: int = 100,
                            safety_margin: float = 0.0,
                            check_all: bool = False) -> bool:
        """SAT 路徑碰撞檢測 - 逐點插值

        Args:
            check_all: 如果為 True，強制檢查所有步驟（不提早終止），用於公平比較
        """
        polygon = Polygon(0, 0, 0, robot_vertices)
        has_collision = False

        for i in range(interpolation_steps + 1):
            t = i / interpolation_steps
            dtheta = end.theta - start.theta
            if dtheta > math.pi:
                dtheta -= 2 * math.pi
            elif dtheta < -math.pi:
                dtheta += 2 * math.pi

            config = Config(
                x=start.x + t * (end.x - start.x),
                y=start.y + t * (end.y - start.y),
                theta=start.theta + t * dtheta
            )

            polygon.set_config(config)

            for obs in obstacles:
                if self.check_collision(polygon, obs, safety_margin):
                    if not check_all:
                        return True
                    has_collision = True

        return has_collision


# ============================================================================
# 神經網絡模型 (SimpleUNet from Edition 5)
# ============================================================================

class SimpleUNet(nn.Module):
    """Edition 5: 簡化的 U-Net"""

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


# ============================================================================
# 神經網絡碰撞檢測器
# ============================================================================

class CollisionDetectorNN:
    """神經網絡碰撞檢測 - 預測 swept area 後檢查碰撞"""

    def __init__(self, model_path: str, device: str = 'cuda', image_size: int = 128):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.image_size = image_size

        # 載入模型
        print(f"載入模型: {model_path}")
        self.model = SimpleUNet(in_channels=2).to(self.device)

        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        print(f"模型載入完成 (Val IoU: {checkpoint.get('val_iou', 'N/A'):.4f})")
        print(f"設備: {self.device}")

    def _polygon_to_mask(self, vertices: List[Tuple[float, float]],
                         center_x: float, center_y: float,
                         scale_factor: float) -> np.ndarray:
        """將多邊形轉換為 mask"""
        mask = np.zeros((self.image_size, self.image_size), dtype=np.float32)

        scaled_vertices = []
        for x, y in vertices:
            sx = (x - center_x) * scale_factor + self.image_size / 2
            sy = (y - center_y) * scale_factor + self.image_size / 2
            scaled_vertices.append((int(sx), int(sy)))

        # 掃描線填充
        if len(scaled_vertices) < 3:
            return mask

        ys = [v[1] for v in scaled_vertices]
        min_y = max(0, min(ys))
        max_y = min(self.image_size - 1, max(ys))

        for y in range(min_y, max_y + 1):
            intersections = []
            n = len(scaled_vertices)

            for i in range(n):
                x1, y1 = scaled_vertices[i]
                x2, y2 = scaled_vertices[(i + 1) % n]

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

    def check_path_collision(self, robot_vertices: List[Tuple[float, float]],
                            start: Config, end: Config,
                            obstacles: List[Polygon],
                            safety_margin: float = 0.0) -> bool:
        """神經網絡路徑碰撞檢測 - 一次預測 swept area"""
        polygon = Polygon(0, 0, 0, robot_vertices)

        # 計算 bounding box 和縮放因子
        polygon.set_config(start)
        start_vertices = polygon.get_global_vertices()
        polygon.set_config(end)
        end_vertices = polygon.get_global_vertices()

        all_vertices = start_vertices + end_vertices
        xs = [v[0] for v in all_vertices]
        ys = [v[1] for v in all_vertices]

        center_x = (min(xs) + max(xs)) / 2
        center_y = (min(ys) + max(ys)) / 2
        world_size = max(max(xs) - min(xs), max(ys) - min(ys))
        scale_factor = (self.image_size * 0.6) / (world_size + 1e-6)

        # 生成輸入 masks
        start_mask = self._polygon_to_mask(start_vertices, center_x, center_y, scale_factor)
        end_mask = self._polygon_to_mask(end_vertices, center_x, center_y, scale_factor)

        # 計算 motion (normalized)
        dx = (end.x - start.x) / (world_size + 1e-6)
        dy = (end.y - start.y) / (world_size + 1e-6)
        dtheta = end.theta - start.theta
        if dtheta > math.pi:
            dtheta -= 2 * math.pi
        elif dtheta < -math.pi:
            dtheta += 2 * math.pi
        dtheta = dtheta / math.pi  # Normalize to [-1, 1]

        # 轉換為 tensor
        input_tensor = torch.stack([
            torch.FloatTensor(start_mask),
            torch.FloatTensor(end_mask)
        ]).unsqueeze(0).to(self.device)

        motion_tensor = torch.FloatTensor([dx, dy, dtheta]).unsqueeze(0).to(self.device)

        # 神經網絡預測 swept area
        with torch.no_grad():
            swept_area = self.model(input_tensor, motion_tensor)
            swept_area = (swept_area.squeeze().cpu().numpy() > 0.5).astype(np.uint8)

        # 檢查與障礙物碰撞
        for obs in obstacles:
            obs_vertices = obs.get_global_vertices()
            obs_mask = self._polygon_to_mask(obs_vertices, center_x, center_y, scale_factor)

            if np.logical_and(swept_area, obs_mask).any():
                return True

        return False


# ============================================================================
# Benchmark
# ============================================================================

def generate_test_data(num_obstacles: int, num_paths: int, seed: int = 42,
                       workspace_scale: float = 1.0, obs_size_scale: float = 1.0):
    """生成測試數據

    Args:
        num_obstacles: 障礙物數量
        num_paths: 路徑數量
        seed: 隨機種子
        workspace_scale: 工作空間縮放（>1 表示更大空間，障礙物更稀疏）
        obs_size_scale: 障礙物尺寸縮放（<1 表示更小的障礙物）
    """
    np.random.seed(seed)

    # 機器人頂點 (三角形)
    robot_vertices = [(-15, -10), (15, -10), (0, 20)]

    # 工作空間範圍
    ws = 200 * workspace_scale

    # 障礙物
    obstacles = []
    for _ in range(num_obstacles):
        x = np.random.uniform(-ws, ws)
        y = np.random.uniform(-ws, ws)
        size = np.random.uniform(15, 40) * obs_size_scale
        obs_verts = [(-size/2, -size/2), (size/2, -size/2), (size/2, size/2), (-size/2, size/2)]
        obstacles.append(Polygon(x, y, 0, obs_verts))

    # 路徑（在較小範圍內，確保不會太靠近邊界）
    path_range = 150 * min(workspace_scale, 1.5)  # 路徑範圍不要太大
    paths = []
    for _ in range(num_paths):
        start = Config(
            x=np.random.uniform(-path_range, path_range),
            y=np.random.uniform(-path_range, path_range),
            theta=np.random.uniform(0, 2*math.pi)
        )
        end = Config(
            x=start.x + np.random.uniform(-80, 80),
            y=start.y + np.random.uniform(-80, 80),
            theta=start.theta + np.random.uniform(-math.pi/3, math.pi/3)
        )
        paths.append((start, end))

    return robot_vertices, obstacles, paths



def run_benchmark(model_path: str):
    """運行基準測試"""
    print("\n" + "="*70)
    print("神經網絡 vs SAT 碰撞檢測速度測試")
    print("="*70)

    # 初始化檢測器
    sat_detector = CollisionDetectorSAT()

    try:
        nn_detector = CollisionDetectorNN(model_path)
    except Exception as e:
        print(f"無法載入神經網絡模型: {e}")
        return

    # 測試配置
    # check_all=False: SAT 提早終止（實際使用情況）
    # check_all=True: SAT 強制檢查全部（公平比較）
    # workspace_scale: 工作空間縮放（100障礙物用3倍大空間，減少碰撞機率）
    # obs_size_scale: 障礙物尺寸縮放
    test_configs = [
        # ===== 提早終止模式 (Early Termination) =====
        {"name": "無障礙物", "num_obs": 0, "num_paths": 50, "interp": 100, "check_all": False},
        {"name": "1障礙物", "num_obs": 1, "num_paths": 50, "interp": 100, "check_all": False},
        {"name": "5障礙物", "num_obs": 5, "num_paths": 50, "interp": 100, "check_all": False},
        {"name": "小規模", "num_obs": 10, "num_paths": 20, "interp": 100, "check_all": False},
        {"name": "中規模", "num_obs": 30, "num_paths": 30, "interp": 100, "check_all": False},
        {"name": "大規模", "num_obs": 50, "num_paths": 50, "interp": 100, "check_all": False},
        {"name": "高插值", "num_obs": 30, "num_paths": 30, "interp": 200, "check_all": False},
        # ===== 強制全檢模式 (Check All - 公平比較) =====
        {"name": "無障礙物[全檢]", "num_obs": 0, "num_paths": 50, "interp": 100, "check_all": True},
        {"name": "1障礙物[全檢]", "num_obs": 1, "num_paths": 50, "interp": 100, "check_all": True},
        {"name": "5障礙物[全檢]", "num_obs": 5, "num_paths": 50, "interp": 100, "check_all": True},
        {"name": "小規模[全檢]", "num_obs": 10, "num_paths": 20, "interp": 100, "check_all": True},
        {"name": "中規模[全檢]", "num_obs": 30, "num_paths": 30, "interp": 100, "check_all": True},
        {"name": "大規模[全檢]", "num_obs": 50, "num_paths": 50, "interp": 100, "check_all": True},
         {"name": "高插值[全檢]", "num_obs": 30, "num_paths": 30, "interp": 200, "check_all": True},
    ]

    results = []

    for config in test_configs:
        check_all = config.get('check_all', False)
        mode_str = "[全檢模式]" if check_all else "[提早終止]"

        print(f"\n{'#'*70}")
        print(f"場景: {config['name']} {mode_str}")
        print(f"  障礙物: {config['num_obs']}, 路徑: {config['num_paths']}, 插值步數: {config['interp']}")
        print(f"{'#'*70}")

        robot_vertices, obstacles, paths = generate_test_data(
            config['num_obs'], config['num_paths']
        )

        # ========== SAT 測試 ==========
        print(f"\n[SAT] 測試中... {mode_str}")
        sat_times = []
        sat_collisions = 0

        for start, end in paths:
            t0 = time.perf_counter()
            result = sat_detector.check_path_collision(
                robot_vertices, start, end, obstacles,
                interpolation_steps=config['interp'],
                check_all=check_all
            )
            sat_times.append((time.perf_counter() - t0) * 1000)
            if result:
                sat_collisions += 1

        sat_mean = np.mean(sat_times)
        sat_total = sum(sat_times)
        print(f"  平均時間: {sat_mean:.2f} ms/路徑")
        print(f"  總時間:   {sat_total:.2f} ms")
        print(f"  碰撞數:   {sat_collisions}/{len(paths)}")

        # ========== 神經網絡測試 ==========
        print("\n[Neural Network] 測試中...")

        # Warmup
        for start, end in paths[:3]:
            _ = nn_detector.check_path_collision(robot_vertices, start, end, obstacles)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        nn_times = []
        nn_collisions = 0

        for start, end in paths:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            result = nn_detector.check_path_collision(robot_vertices, start, end, obstacles)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            nn_times.append((time.perf_counter() - t0) * 1000)
            if result:
                nn_collisions += 1

        nn_mean = np.mean(nn_times)
        nn_total = sum(nn_times)
        print(f"  平均時間: {nn_mean:.2f} ms/路徑")
        print(f"  總時間:   {nn_total:.2f} ms")
        print(f"  碰撞數:   {nn_collisions}/{len(paths)}")

        # ========== 對比 ==========
        speedup = sat_mean / nn_mean if nn_mean > 0 else 0
        print(f"\n對比結果:")
        if speedup > 1:
            print(f"  ⚡ 神經網絡快 {speedup:.2f}x")
        else:
            print(f"  🐌 SAT 快 {1/speedup:.2f}x")

        results.append({
            'name': config['name'],
            'sat_ms': sat_mean,
            'nn_ms': nn_mean,
            'speedup': speedup,
            'sat_collisions': sat_collisions,
            'nn_collisions': nn_collisions
        })

    # 總結
    print("\n" + "="*85)
    print("最終總結")
    print("="*85)

    # 分開顯示兩種模式
    print("\n【提早終止模式】SAT 碰到障礙物就停止")
    print(f"{'場景':<18} {'SAT (ms)':<12} {'NN (ms)':<12} {'加速比':<14} {'碰撞(SAT/NN)':<15}")
    print("-"*75)
    for r in results:
        if '[全檢]' not in r['name']:
            speedup_str = f"{r['speedup']:.2f}x ⚡" if r['speedup'] > 1 else f"{1/r['speedup']:.2f}x 🐌"
            print(f"{r['name']:<18} {r['sat_ms']:<12.2f} {r['nn_ms']:<12.2f} {speedup_str:<14} {r['sat_collisions']}/{r['nn_collisions']}")

    print("\n【全檢模式】SAT 強制檢查所有步驟（公平比較）")
    print(f"{'場景':<18} {'SAT (ms)':<12} {'NN (ms)':<12} {'加速比':<14} {'碰撞(SAT/NN)':<15}")
    print("-"*75)
    for r in results:
        if '[全檢]' in r['name']:
            speedup_str = f"{r['speedup']:.2f}x ⚡" if r['speedup'] > 1 else f"{1/r['speedup']:.2f}x 🐌"
            print(f"{r['name']:<18} {r['sat_ms']:<12.2f} {r['nn_ms']:<12.2f} {speedup_str:<14} {r['sat_collisions']}/{r['nn_collisions']}")

    print("="*85)


if __name__ == "__main__":
    import sys

    # 模型路徑
    model_path = "/home/morris/neural_swept_area_of_2d_rigid/best_model_ed5.pth"

    if len(sys.argv) > 1:
        model_path = sys.argv[1]

    run_benchmark(model_path)
