#!/usr/bin/env python3
"""
SAT vs Proposed 碰撞檢測 — 畫布可視化

在 2D 世界空間上繪製：機器人軌跡、障礙物、碰撞結果
"""

import torch
import torch.nn as nn
import numpy as np
import math
import time
import sys
import os

sys.path.insert(0, '/home/morris/swept')
from sat import SAT, Config as SATConfig, Polygon as SATPolygon

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon, FancyArrowPatch
from matplotlib.collections import PatchCollection


# ── Edition 7 模型 ──────────────────────────────────────────────────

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


class NNDetector:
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

    def predict_swept_and_check(self, robot_verts, start, end, obstacles):
        """Predict swept area, convert back to world-space polygon boundary, check collisions"""
        cos_s, sin_s = math.cos(start.theta), math.sin(start.theta)
        cos_e, sin_e = math.cos(end.theta), math.sin(end.theta)
        sv = [(start.x + vx * cos_s - vy * sin_s,
               start.y + vx * sin_s + vy * cos_s) for vx, vy in robot_verts]
        ev = [(end.x + vx * cos_e - vy * sin_e,
               end.y + vx * sin_e + vy * cos_e) for vx, vy in robot_verts]
        all_v = sv + ev
        xs_all = [v[0] for v in all_v]; ys_all = [v[1] for v in all_v]
        cx = (min(xs_all) + max(xs_all)) / 2; cy = (min(ys_all) + max(ys_all)) / 2
        ws = max(max(xs_all) - min(xs_all), max(ys_all) - min(ys_all))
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
            raw = out.squeeze().cpu().float().numpy()
            swept = (raw > 0.5).astype(np.uint8)

        # Convert swept area mask back to world-space points for visualization
        swept_world_pts = []
        for py in range(self.IMG):
            for px in range(self.IMG):
                if swept[py, px]:
                    wx = (px - self.IMG / 2) / sf + cx
                    wy = -(py - self.IMG / 2) / sf + cy
                    swept_world_pts.append((wx, wy))

        # Check obstacle collisions (只檢查視野範圍內的障礙物)
        half_view = self.IMG / (2 * sf)
        view_xmin, view_xmax = cx - half_view, cx + half_view
        view_ymin, view_ymax = cy - half_view, cy + half_view

        collision = False
        colliding_obs_indices = []
        for i, obs in enumerate(obstacles):
            ov = obs.get_global_vertices()
            ox = [v[0] for v in ov]; oy = [v[1] for v in ov]
            if max(ox) < view_xmin or min(ox) > view_xmax:
                continue
            if max(oy) < view_ymin or min(oy) > view_ymax:
                continue
            om = self._poly_mask(ov, cx, cy, sf)
            if np.logical_and(swept, om > 0).any():
                collision = True
                colliding_obs_indices.append(i)

        return {
            'collision': collision,
            'colliding_obs': colliding_obs_indices,
            'swept_world_pts': swept_world_pts,
            'swept_mask': swept,
            'cx': cx, 'cy': cy, 'sf': sf,
        }


# ── Helpers ─────────────────────────────────────────────────────────

def transform_verts(verts, config):
    c, s = math.cos(config.theta), math.sin(config.theta)
    return [(config.x + vx * c - vy * s, config.y + vx * s + vy * c)
            for vx, vy in verts]


def interpolate_configs(start, end, steps):
    dtheta = end.theta - start.theta
    if dtheta > math.pi: dtheta -= 2 * math.pi
    elif dtheta < -math.pi: dtheta += 2 * math.pi
    configs = []
    for i in range(steps + 1):
        t = i / steps
        configs.append(SATConfig(
            start.x + t * (end.x - start.x),
            start.y + t * (end.y - start.y),
            start.theta + t * dtheta))
    return configs


def make_obstacles(n, seed=42):
    rng = np.random.RandomState(seed)
    ws = 200 + n * 3
    obs = []
    for _ in range(n):
        x = rng.uniform(-ws, ws)
        y = rng.uniform(-ws, ws)
        sz = rng.uniform(15, 40)
        obs.append(SATPolygon(x, y, 0,
                              [(-sz/2, -sz/2), (sz/2, -sz/2), (sz/2, sz/2), (-sz/2, sz/2)]))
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


def compute_view_bounds(robot_verts, configs, obstacles, margin=40):
    """Compute axis limits from all geometry"""
    all_pts = []
    for cfg in configs:
        all_pts.extend(transform_verts(robot_verts, cfg))
    for obs in obstacles:
        all_pts.extend(obs.get_global_vertices())
    if not all_pts:
        return -300, 300, -300, 300
    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    return min(xs) - margin, max(xs) + margin, min(ys) - margin, max(ys) + margin


# ── Canvas Drawing ──────────────────────────────────────────────────

def draw_canvas(ax, robot_verts, start, end, obstacles, interp_steps,
                sat_result, nn_result, title, method_label):
    """
    Draw a 2D world-space canvas showing:
    - Grid background
    - Obstacles (gray)
    - Robot at each interpolation step (transparent trail)
    - Start / End robot (highlighted)
    - Path line
    - Collision markers
    """
    configs = interpolate_configs(start, end, interp_steps)
    xmin, xmax, ymin, ymax = compute_view_bounds(robot_verts, configs, obstacles)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.15, linewidth=0.5)

    # Background color
    ax.set_facecolor('#f8f9fa')

    # Obstacles
    for i, obs in enumerate(obstacles):
        ov = obs.get_global_vertices()
        is_hit = i in nn_result.get('colliding_obs', []) if method_label == 'NN' else False
        fc = '#e74c3c' if is_hit else '#7f8c8d'
        ec = '#c0392b' if is_hit else '#2c3e50'
        lw = 2.5 if is_hit else 1
        alpha = 0.7 if is_hit else 0.4
        poly = MplPolygon(ov, closed=True, facecolor=fc, edgecolor=ec,
                          linewidth=lw, alpha=alpha, zorder=2)
        ax.add_patch(poly)

    # Robot trail (every N steps)
    show_every = max(1, interp_steps // 15)
    col_step = sat_result['step'] if sat_result['collision'] else -1

    for i, cfg in enumerate(configs):
        if i % show_every != 0 and i != col_step:
            continue
        verts = transform_verts(robot_verts, cfg)
        progress = i / interp_steps

        if col_step >= 0 and i == col_step:
            fc = '#e74c3c'
            ec = '#c0392b'
            alpha = 0.75
            lw = 2.5
        elif col_step >= 0 and i > col_step:
            fc = '#e74c3c'
            ec = '#c0392b'
            alpha = 0.15
            lw = 0.5
        else:
            fc = plt.cm.Blues(0.3 + 0.5 * progress)
            ec = '#2c3e50'
            alpha = 0.15 + 0.25 * progress
            lw = 0.8
        poly = MplPolygon(verts, closed=True, facecolor=fc, edgecolor=ec,
                          linewidth=lw, alpha=alpha, zorder=3)
        ax.add_patch(poly)

    # Start robot (green)
    sv = transform_verts(robot_verts, start)
    poly_s = MplPolygon(sv, closed=True, facecolor='#27ae60', edgecolor='#1e8449',
                         linewidth=2, alpha=0.8, zorder=5)
    ax.add_patch(poly_s)

    # End robot (orange)
    ev = transform_verts(robot_verts, end)
    poly_e = MplPolygon(ev, closed=True, facecolor='#f39c12', edgecolor='#d68910',
                         linewidth=2, alpha=0.8, zorder=5)
    ax.add_patch(poly_e)

    # Path centerline
    path_x = [c.x for c in configs]
    path_y = [c.y for c in configs]
    ax.plot(path_x, path_y, '--', color='#34495e', linewidth=1.2, alpha=0.5, zorder=4)

    # Start / End markers
    ax.plot(start.x, start.y, 'o', color='#27ae60', markersize=8, zorder=6)
    ax.plot(end.x, end.y, 's', color='#f39c12', markersize=8, zorder=6)

    # Collision marker
    if col_step >= 0 and method_label == 'SAT':
        cc = configs[col_step]
        ax.plot(cc.x, cc.y, 'X', color='#e74c3c', markersize=18, markeredgewidth=3,
                zorder=7)
        ax.annotate(f'Collision\nstep {col_step}', (cc.x, cc.y),
                    textcoords="offset points", xytext=(15, 15),
                    fontsize=9, fontweight='bold', color='#e74c3c',
                    arrowprops=dict(arrowstyle='->', color='#e74c3c', lw=1.5),
                    zorder=8)

    ax.set_title(title, fontsize=12, fontweight='bold', pad=10)


def draw_nn_swept_overlay(ax, robot_verts, start, end, obstacles, nn_info):
    """Draw NN swept area as scatter overlay on world canvas"""
    pts = nn_info['swept_world_pts']
    if pts:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.scatter(xs, ys, c='#e74c3c', s=0.3, alpha=0.15, zorder=2.5, rasterized=True)


# ── Main Visualization ──────────────────────────────────────────────

def main():
    model_path = '/home/morris/swept/best_model_ed7.pth'
    robot_verts = [(-15, -10), (15, -10), (0, 20)]
    interp_steps = 100
    save_dir = '/home/morris/swept/benchmark_vis'
    os.makedirs(save_dir, exist_ok=True)

    print("Loading Edition7 model...")
    nn_det = NNDetector(model_path)

    # Warmup
    dummy_obs = make_obstacles(3, seed=0)
    dummy_paths = make_paths(2, seed=0)
    for s, e in dummy_paths:
        nn_det.predict_swept_and_check(robot_verts, s, e, dummy_obs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    paths = make_paths(30, seed=123)
    obstacle_scenarios = [5, 10, 20, 30, 50, 75, 100]

    # ── For each scenario, find interesting paths (collision / disagree) ──
    for n_obs in obstacle_scenarios:
        obstacles = make_obstacles(n_obs)

        print(f"\n=== {n_obs} obstacles ===")

        # Collect results for all paths
        cases = []
        for pi, (s, e) in enumerate(paths):
            # SAT
            t0 = time.perf_counter()
            det = SAT(robot_verts, s, e, obstacles, interpolation_steps=interp_steps)
            sat_r = det.check_collision()
            sat_time = (time.perf_counter() - t0) * 1e6

            # NN
            if torch.cuda.is_available(): torch.cuda.synchronize()
            t0 = time.perf_counter()
            nn_r = nn_det.predict_swept_and_check(robot_verts, s, e, obstacles)
            if torch.cuda.is_available(): torch.cuda.synchronize()
            nn_time = (time.perf_counter() - t0) * 1e6

            cases.append({
                'pi': pi, 's': s, 'e': e,
                'sat_r': sat_r, 'nn_r': nn_r,
                'sat_time': sat_time, 'nn_time': nn_time,
                'agree': sat_r['collision'] == nn_r['collision'],
            })

        # Pick interesting paths: collision, free, disagree
        col_cases = [c for c in cases if c['sat_r']['collision']]
        free_cases = [c for c in cases if not c['sat_r']['collision'] and c['agree']]
        disagree_cases = [c for c in cases if not c['agree']]

        # Select up to 4 paths to show
        show = []
        if col_cases: show.append(col_cases[0])
        if len(col_cases) > 1: show.append(col_cases[1])
        if free_cases: show.append(free_cases[0])
        if disagree_cases: show.append(disagree_cases[0])
        if len(show) < 4 and len(free_cases) > 1:
            show.append(free_cases[1])
        show = show[:4]

        if not show:
            show = cases[:4]

        # Draw canvas: 2 rows x len(show) cols
        # Top row: SAT, Bottom row: NN
        n_cols = len(show)
        fig, axes = plt.subplots(2, n_cols, figsize=(7 * n_cols, 12))
        if n_cols == 1:
            axes = axes.reshape(2, 1)

        for ci, case in enumerate(show):
            s, e = case['s'], case['e']
            sat_r, nn_r = case['sat_r'], case['nn_r']

            sat_col = sat_r['collision']
            nn_col = nn_r['collision']
            agree = case['agree']
            tag = "AGREE" if agree else "DISAGREE"
            tag_color = '#27ae60' if agree else '#e74c3c'

            sat_status = f"COLLISION (step {sat_r['step']})" if sat_col else "FREE"
            nn_status = f"COLLISION ({len(nn_r['colliding_obs'])} obs)" if nn_col else "FREE"
            proposed_label = "Proposed"

            # SAT canvas
            ax_sat = axes[0, ci]
            draw_canvas(ax_sat, robot_verts, s, e, obstacles, interp_steps,
                        sat_r, nn_r,
                        f'SAT: {sat_status}',
                        'SAT')

            # NN canvas
            ax_nn = axes[1, ci]
            draw_canvas(ax_nn, robot_verts, s, e, obstacles, interp_steps,
                        sat_r, nn_r,
                        f'{proposed_label}: {nn_status}',
                        'NN')
            # Overlay NN swept area
            draw_nn_swept_overlay(ax_nn, robot_verts, s, e, obstacles, nn_r)

            # Mark colliding obstacles red in NN view
            for obs_idx in nn_r['colliding_obs']:
                obs = obstacles[obs_idx]
                ov = obs.get_global_vertices()
                poly = MplPolygon(ov, closed=True, facecolor='#e74c3c',
                                  edgecolor='#c0392b', linewidth=2.5, alpha=0.6, zorder=6)
                ax_nn.add_patch(poly)

            # Column header annotation
            ax_sat.annotate(f'Path #{case["pi"]}  [{tag}]',
                            xy=(0.5, 1.12), xycoords='axes fraction',
                            fontsize=11, fontweight='bold', ha='center',
                            color=tag_color)

        # Row labels
        axes[0, 0].set_ylabel('SAT\n(100-step interpolation)', fontsize=13,
                               fontweight='bold', labelpad=15)
        axes[1, 0].set_ylabel('Proposed Method\n(swept area prediction)', fontsize=13,
                               fontweight='bold', labelpad=15)

        fig.suptitle(f'Collision Detection Canvas  |  {n_obs} Obstacles  |  interp={interp_steps} steps',
                     fontsize=16, fontweight='bold', y=1.02)

        # Legend
        from matplotlib.lines import Line2D
        legend_elements = [
            MplPolygon([(0,0)], closed=True, facecolor='#27ae60', edgecolor='#1e8449',
                       linewidth=2, label='Start'),
            MplPolygon([(0,0)], closed=True, facecolor='#f39c12', edgecolor='#d68910',
                       linewidth=2, label='End'),
            MplPolygon([(0,0)], closed=True, facecolor='#7f8c8d', edgecolor='#2c3e50',
                       linewidth=1, alpha=0.4, label='Obstacle'),
            MplPolygon([(0,0)], closed=True, facecolor='#e74c3c', edgecolor='#c0392b',
                       linewidth=2, alpha=0.6, label='Hit Obstacle'),
            Line2D([0], [0], marker='X', color='#e74c3c', markersize=12,
                   linestyle='None', label='Collision Point'),
        ]
        fig.legend(handles=legend_elements, loc='lower center', ncol=5,
                   fontsize=10, frameon=True, fancybox=True, shadow=True,
                   bbox_to_anchor=(0.5, -0.02))

        plt.tight_layout()
        out = os.path.join(save_dir, f'canvas_{n_obs}obs.png')
        plt.savefig(out, dpi=150, bbox_inches='tight')
        plt.close()

        n_agree = sum(1 for c in cases if c['agree'])
        sat_avg = np.mean([c['sat_time'] for c in cases]) / 1000
        nn_avg = np.mean([c['nn_time'] for c in cases]) / 1000
        print(f"  SAT avg: {sat_avg:.2f} ms  |  NN avg: {nn_avg:.2f} ms  |"
              f"  Agreement: {n_agree}/{len(cases)}")
        print(f"  Saved: {out}")

    print(f"\nAll canvas images saved to: {save_dir}/")


if __name__ == '__main__':
    main()
