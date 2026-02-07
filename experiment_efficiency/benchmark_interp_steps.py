#!/usr/bin/env python3
"""
SAT vs Proposed — 插值步數對計算時間的影響

固定障礙物數量為 10，改變路徑離散化的插值步數 (50, 100, 200)。
驗證神經網路方法的計算成本與插值精度無關的特性。
"""

import torch
import torch.nn as nn
import numpy as np
import math
import time
import sys

sys.path.insert(0, '/home/morris/swept')
from sat import SAT, Config as SATConfig, Polygon as SATPolygon

# ── Edition 7 模型定義 ──────────────────────────────────────────────

class SimpleUNetEd7(nn.Module):
    def __init__(self, in_channels=2):
        super().__init__()
        self.enc1 = self._block(in_channels + 3, 32)
        self.enc2 = self._block(32, 64)
        self.enc3 = self._block(64, 128)
        self.enc4 = self._block(128, 256)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU())
        self.dec4 = self._block(512 + 256, 256)
        self.dec3 = self._block(256 + 128, 128)
        self.dec2 = self._block(128 + 64, 64)
        self.dec1 = self._block(64 + 32, 32)
        self.out_conv = nn.Conv2d(32, 1, 1)
        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

    def _block(self, ic, oc):
        return nn.Sequential(
            nn.Conv2d(ic, oc, 3, padding=1), nn.BatchNorm2d(oc), nn.ReLU(),
            nn.Conv2d(oc, oc, 3, padding=1), nn.BatchNorm2d(oc), nn.ReLU())

    def forward(self, x, motion):
        b, _, h, w = x.shape
        m = motion.view(b, 3, 1, 1).expand(b, 3, h, w)
        x = torch.cat([x, m], dim=1)
        e1 = self.enc1(x);  p1 = self.pool(e1)
        e2 = self.enc2(p1); p2 = self.pool(e2)
        e3 = self.enc3(p2); p3 = self.pool(e3)
        e4 = self.enc4(p3); p4 = self.pool(e4)
        bt = self.bottleneck(p4)
        d4 = self.dec4(torch.cat([self.up(bt), e4], 1))
        d3 = self.dec3(torch.cat([self.up(d4), e3], 1))
        d2 = self.dec2(torch.cat([self.up(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up(d2), e1], 1))
        return torch.sigmoid(self.out_conv(d1))


# ── NN 碰撞檢測封裝 ────────────────────────────────────────────────

class NNCollisionDetector:
    IMG = 128

    def __init__(self, model_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = SimpleUNetEd7(in_channels=2).to(self.device)
        ckpt = torch.load(model_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.model.eval()
        if torch.cuda.is_available():
            self.model = self.model.half()

    def _poly_mask(self, verts, cx, cy, sf):
        mask = np.zeros((self.IMG, self.IMG), dtype=np.float32)
        scaled = [(int((x - cx) * sf + self.IMG / 2),
                    int(self.IMG / 2 - (y - cy) * sf)) for x, y in verts]
        if len(scaled) < 3:
            return mask
        ys = [v[1] for v in scaled]
        for y in range(max(0, min(ys)), min(self.IMG - 1, max(ys)) + 1):
            xs = []
            n = len(scaled)
            for i in range(n):
                x1, y1 = scaled[i]
                x2, y2 = scaled[(i + 1) % n]
                if (y1 <= y < y2) or (y2 <= y < y1):
                    if y2 != y1:
                        xs.append(int(x1 + (y - y1) * (x2 - x1) / (y2 - y1)))
            xs.sort()
            for i in range(0, len(xs) - 1, 2):
                mask[y, max(0, xs[i]):min(self.IMG, xs[i + 1] + 1)] = 1
        return mask

    def check(self, robot_verts, start, end, obstacles):
        cos_s, sin_s = math.cos(start.theta), math.sin(start.theta)
        cos_e, sin_e = math.cos(end.theta), math.sin(end.theta)
        sv = [(start.x + vx * cos_s - vy * sin_s,
               start.y + vx * sin_s + vy * cos_s) for vx, vy in robot_verts]
        ev = [(end.x + vx * cos_e - vy * sin_e,
               end.y + vx * sin_e + vy * cos_e) for vx, vy in robot_verts]
        all_v = sv + ev
        xs = [v[0] for v in all_v]; ys = [v[1] for v in all_v]
        cx = (min(xs) + max(xs)) / 2; cy = (min(ys) + max(ys)) / 2
        ws = max(max(xs) - min(xs), max(ys) - min(ys))
        sf = (self.IMG * 0.6) / (ws + 1e-6)

        sm = self._poly_mask(sv, cx, cy, sf)
        em = self._poly_mask(ev, cx, cy, sf)

        dx = (end.x - start.x) / (ws + 1e-6)
        dy = (end.y - start.y) / (ws + 1e-6)
        dt = end.theta - start.theta
        if dt > math.pi: dt -= 2 * math.pi
        elif dt < -math.pi: dt += 2 * math.pi
        dt /= math.pi

        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        inp = torch.zeros(1, 2, self.IMG, self.IMG, dtype=dtype, device=self.device)
        inp[0, 0] = torch.from_numpy(sm)
        inp[0, 1] = torch.from_numpy(em)
        mot = torch.tensor([[dx, dy, dt]], dtype=dtype, device=self.device)

        with torch.no_grad():
            out = self.model(inp, mot)
            swept = (out.squeeze().cpu().numpy() > 0.5).astype(np.uint8)

        half_view = self.IMG / (2 * sf)
        view_xmin, view_xmax = cx - half_view, cx + half_view
        view_ymin, view_ymax = cy - half_view, cy + half_view

        for obs in obstacles:
            ov = obs.get_global_vertices()
            ox = [v[0] for v in ov]; oy = [v[1] for v in ov]
            if max(ox) < view_xmin or min(ox) > view_xmax:
                continue
            if max(oy) < view_ymin or min(oy) > view_ymax:
                continue
            om = self._poly_mask(ov, cx, cy, sf)
            if np.logical_and(swept, om > 0).any():
                return True
        return False


# ── 測試數據生成 ────────────────────────────────────────────────────

def make_obstacles(n, seed=42):
    rng = np.random.RandomState(seed)
    ws = 200 + n * 3
    obs = []
    for _ in range(n):
        x = rng.uniform(-ws, ws)
        y = rng.uniform(-ws, ws)
        s = rng.uniform(15, 40)
        obs.append(SATPolygon(x, y, 0,
                              [(-s/2, -s/2), (s/2, -s/2), (s/2, s/2), (-s/2, s/2)]))
    return obs


def make_paths(n, seed=123):
    rng = np.random.RandomState(seed)
    paths = []
    for _ in range(n):
        sx, sy = rng.uniform(-150, 150), rng.uniform(-150, 150)
        st = rng.uniform(0, 2 * math.pi)
        ex = sx + rng.uniform(-80, 80)
        ey = sy + rng.uniform(-80, 80)
        et = st + rng.uniform(-math.pi / 3, math.pi / 3)
        paths.append((SATConfig(sx, sy, st), SATConfig(ex, ey, et)))
    return paths


# ── Benchmark ───────────────────────────────────────────────────────

def benchmark():
    model_path = '/home/morris/swept/best_model_ed7.pth'
    robot_verts = [(-15, -10), (15, -10), (0, 20)]
    num_paths = 50
    n_obs = 10  # 固定障礙物數量
    interp_steps_list = [50, 100, 200]

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'

    print("=" * 70)
    print("  SAT vs Proposed  —  插值步數對計算時間的影響")
    print(f"  GPU: {gpu_name}")
    print(f"  固定障礙物: {n_obs}  |  路徑數: {num_paths}")
    print(f"  插值步數: {interp_steps_list}")
    print("=" * 70)

    # 載入 NN
    print("\n載入 Edition7 模型...")
    nn_det = NNCollisionDetector(model_path)

    # Warmup
    dummy_obs = make_obstacles(5, seed=0)
    dummy_paths = make_paths(3, seed=0)
    for s, e in dummy_paths:
        nn_det.check(robot_verts, s, e, dummy_obs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    paths = make_paths(num_paths)
    obstacles = make_obstacles(n_obs)

    results = []

    for interp_steps in interp_steps_list:
        # ── SAT ──
        sat_times = []
        sat_col = 0
        for s, e in paths:
            det = SAT(robot_verts, s, e, obstacles, interpolation_steps=interp_steps)
            t0 = time.perf_counter()
            r = det.check_collision()
            sat_times.append((time.perf_counter() - t0) * 1e6)
            if r['collision']:
                sat_col += 1

        # ── NN (與插值步數無關) ──
        nn_times = []
        nn_col = 0
        for s, e in paths:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            r = nn_det.check(robot_verts, s, e, obstacles)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            nn_times.append((time.perf_counter() - t0) * 1e6)
            if r:
                nn_col += 1

        sat_avg = np.mean(sat_times)
        sat_med = np.median(sat_times)
        nn_avg = np.mean(nn_times)
        nn_med = np.median(nn_times)

        results.append({
            'steps': interp_steps,
            'sat_avg_us': sat_avg,
            'sat_med_us': sat_med,
            'nn_avg_us': nn_avg,
            'nn_med_us': nn_med,
            'sat_col': sat_col,
            'nn_col': nn_col,
        })

        winner = "SAT" if sat_avg < nn_avg else "NN"
        ratio = max(sat_avg, nn_avg) / min(sat_avg, nn_avg) if min(sat_avg, nn_avg) > 0 else 0
        print(f"\n  插值步數={interp_steps:>4d}  |  SAT {sat_avg:>10.1f} μs  |  NN {nn_avg:>10.1f} μs  |  {winner} 快 {ratio:.1f}x  |  碰撞 SAT:{sat_col} NN:{nn_col}")

    # ── 結果表格 ──
    print("\n")
    print("=" * 100)
    print(f"{'插值步數':>8}  {'SAT 平均(μs)':>14}  {'SAT 中位(μs)':>14}  {'NN 平均(μs)':>14}  {'NN 中位(μs)':>14}  {'勝者':>6}  {'SAT/NN':>8}")
    print("-" * 100)
    for r in results:
        winner = "SAT" if r['sat_avg_us'] < r['nn_avg_us'] else "NN"
        ratio = r['sat_avg_us'] / r['nn_avg_us'] if r['nn_avg_us'] > 0 else 0
        print(f"{r['steps']:>8d}  {r['sat_avg_us']:>14.1f}  {r['sat_med_us']:>14.1f}  {r['nn_avg_us']:>14.1f}  {r['nn_med_us']:>14.1f}  {winner:>6}  {ratio:>7.2f}x")
    print("=" * 100)

    # ── 畫圖 ──
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        steps_list = [r['steps'] for r in results]
        sat_avgs = [r['sat_avg_us'] / 1000 for r in results]  # → ms
        nn_avgs  = [r['nn_avg_us'] / 1000 for r in results]

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # (1) Time vs Interpolation Steps
        ax = axes[0]
        ax.plot(steps_list, sat_avgs, 'o-', color='#e74c3c', linewidth=2.5, markersize=10, label='SAT')
        ax.plot(steps_list, nn_avgs, 's-', color='#3498db', linewidth=2.5, markersize=10, label='Proposed')
        ax.set_xlabel('Interpolation Steps', fontsize=13)
        ax.set_ylabel('Avg Time per Detection (ms)', fontsize=13)
        ax.set_title('Computation Time vs Interpolation Steps\n(Fixed: 10 obstacles)', fontsize=14, fontweight='bold')
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(steps_list)

        # 標註數值
        for x, y in zip(steps_list, sat_avgs):
            ax.annotate(f'{y:.2f} ms', (x, y), textcoords="offset points",
                        xytext=(0, 12), ha='center', fontsize=10, fontweight='bold', color='#e74c3c')
        for x, y in zip(steps_list, nn_avgs):
            ax.annotate(f'{y:.2f} ms', (x, y), textcoords="offset points",
                        xytext=(0, -18), ha='center', fontsize=10, fontweight='bold', color='#3498db')

        # (2) Speed Ratio (SAT / Proposed)
        ax = axes[1]
        ratios = [s / n if n > 0 else 0 for s, n in zip(sat_avgs, nn_avgs)]
        colors = ['#2ecc71' if r < 1 else '#e74c3c' for r in ratios]
        bars = ax.bar(range(len(steps_list)), ratios, color=colors, edgecolor='black',
                      alpha=0.85, width=0.5)
        ax.axhline(y=1.0, color='black', linestyle='--', linewidth=1.5, label='Equal')
        ax.set_xticks(range(len(steps_list)))
        ax.set_xticklabels([str(s) for s in steps_list])
        ax.set_xlabel('Interpolation Steps', fontsize=13)
        ax.set_ylabel('SAT Time / Proposed Time', fontsize=13)
        ax.set_title('Speed Ratio vs Interpolation Steps\n(<1 = SAT wins, >1 = Proposed wins)', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')
        for bar, r in zip(bars, ratios):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                    f'{r:.2f}x', ha='center', va='bottom', fontsize=12, fontweight='bold')

        plt.suptitle(f'Impact of Interpolation Steps on Collision Detection Time\n'
                     f'(GPU: {gpu_name} | {n_obs} obstacles | {num_paths} paths)',
                     fontsize=15, fontweight='bold', y=1.04)
        plt.tight_layout()
        out_path = '/home/morris/swept/benchmark_interp_steps.png'
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"\n圖表已儲存: {out_path}")
    except Exception as e:
        print(f"\n繪圖失敗: {e}")


if __name__ == '__main__':
    benchmark()
