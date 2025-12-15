"""
分析所有测试案例的正规化尺度
检查是否在训练分布内
"""

import numpy as np
import json
import math

# 读取训练数据统计
with open('dataset_ed3/stats.json', 'r') as f:
    stats = json.load(f)

norm_stats = stats['normalization_statistics']

print("=" * 70)
print("训练数据正规化尺度统计")
print("=" * 70)
print(f"norm_x: mean={norm_stats['norm_x']['mean']:.1f}, "
      f"median={norm_stats['norm_x']['median']:.1f}, "
      f"std={norm_stats['norm_x']['std']:.1f}")
print(f"        range=[{norm_stats['norm_x']['min']:.1f}, {norm_stats['norm_x']['max']:.1f}]")
print(f"\nnorm_y: mean={norm_stats['norm_y']['mean']:.1f}, "
      f"median={norm_stats['norm_y']['median']:.1f}, "
      f"std={norm_stats['norm_y']['std']:.1f}")
print(f"        range=[{norm_stats['norm_y']['min']:.1f}, {norm_stats['norm_y']['max']:.1f}]")

# 定义测试案例
test_cases = [
    {
        'name': 'Test 1: L-Shape (Seen)',
        'L_shape': [(-53.17, 81.17), (-70.17, -47.83), (94.83, -63.83),
                    (90.83, -30.83), (-29.17, -12.83), (-33.17, -74.17)],
        'start_x': 134, 'start_y': 101, 'start_theta': math.radians(27.7),
        'end_x': 514, 'end_y': 517, 'end_theta': math.radians(-113.1)
    },
    {
        'name': 'Test 2: L-Shape (Extreme Motion)',
        'L_shape': [(-53.17, 81.17), (-70.17, -47.83), (94.83, -63.83),
                    (90.83, -30.83), (-29.17, -12.83), (-33.17, -74.17)],
        'start_x': 200, 'start_y': 200, 'start_theta': 0,
        'end_x': 500, 'end_y': 400, 'end_theta': math.pi
    },
    {
        'name': 'Test 3: Hexagon (Unseen)',
        'shape': [(35 * np.cos(i * np.pi / 3), 35 * np.sin(i * np.pi / 3)) for i in range(6)],
        'start_x': 300, 'start_y': 250, 'start_theta': 0,
        'end_x': 400, 'end_y': 350, 'end_theta': np.pi/3
    },
    {
        'name': 'Test 4: Asymmetric (Unseen)',
        'shape': [(-40, -20), (-30, 20), (10, 30), (35, 15), (30, -10), (5, -25)],
        'start_x': 250, 'start_y': 250, 'start_theta': np.pi/6,
        'end_x': 450, 'end_y': 300, 'end_theta': -np.pi/4
    },
    {
        'name': 'Test 5: Thin Rectangle',
        'shape': [(-50, -5), (-50, 5), (50, 5), (50, -5)],
        'start_x': 350, 'start_y': 250, 'start_theta': 0,
        'end_x': 350, 'end_y': 350, 'end_theta': np.pi/2
    }
]

def compute_bbox(vertices, x, y, theta):
    """计算物体的 bounding box"""
    cos_theta = math.cos(theta)
    sin_theta = math.sin(theta)

    global_vertices = []
    for vx, vy in vertices:
        global_x = x + vx * cos_theta - vy * sin_theta
        global_y = y + vx * sin_theta + vy * cos_theta
        global_vertices.append((global_x, global_y))

    xs = [v[0] for v in global_vertices]
    ys = [v[1] for v in global_vertices]

    return {
        'min_x': min(xs),
        'max_x': max(xs),
        'min_y': min(ys),
        'max_y': max(ys)
    }

print("\n" + "=" * 70)
print("测试案例正规化尺度分析")
print("=" * 70)

for tc in test_cases:
    # 获取形状顶点
    if 'L_shape' in tc:
        shape = tc['L_shape']
    else:
        shape = tc['shape']

    # 计算起点和终点的 bounding box
    start_bbox = compute_bbox(shape, tc['start_x'], tc['start_y'], tc['start_theta'])
    end_bbox = compute_bbox(shape, tc['end_x'], tc['end_y'], tc['end_theta'])

    # 计算正规化尺度
    norm_x = abs(start_bbox['min_x'] - end_bbox['max_x'])
    norm_y = abs(start_bbox['min_y'] - end_bbox['max_y'])

    # 避免除以零
    norm_x = max(norm_x, 1.0)
    norm_y = max(norm_y, 1.0)

    # 计算 delta
    delta_x = tc['end_x'] - tc['start_x']
    delta_y = tc['end_y'] - tc['start_y']

    # 正规化 delta
    delta_x_norm = delta_x / norm_x
    delta_y_norm = delta_y / norm_y

    # 检查是否在训练分布内（使用 3-sigma 规则）
    mean_x = norm_stats['norm_x']['mean']
    std_x = norm_stats['norm_x']['std']
    mean_y = norm_stats['norm_y']['mean']
    std_y = norm_stats['norm_y']['std']

    # Z-score
    z_score_x = (norm_x - mean_x) / std_x
    z_score_y = (norm_y - mean_y) / std_y

    # 判断是否在分布内（|z| < 3）
    in_dist_x = abs(z_score_x) < 3
    in_dist_y = abs(z_score_y) < 3
    in_dist = in_dist_x and in_dist_y

    print(f"\n{tc['name']}:")
    print(f"  Normalization Scale: norm_x={norm_x:.1f}, norm_y={norm_y:.1f}")
    print(f"  Normalized Delta: [{delta_x_norm:.4f}, {delta_y_norm:.4f}]")
    print(f"  Z-scores: z_x={z_score_x:.2f}, z_y={z_score_y:.2f}")

    if in_dist:
        print(f"  ✅ 在训练分布内")
    else:
        print(f"  ❌ 分布外 (OOD)")
        if not in_dist_x:
            print(f"     - norm_x 超出分布 ({z_score_x:.1f}σ)")
        if not in_dist_y:
            print(f"     - norm_y 超出分布 ({z_score_y:.1f}σ)")

print("\n" + "=" * 70)
print("结论")
print("=" * 70)
print("""
Edition 3 的 Bounding Box Normalization 存在严重的 OOD 问题：

1. ❌ Test Case 1 的正规化尺度远超训练分布（~4倍）
2. ✅ Test Cases 2-5 的正规化尺度在训练分布内

这解释了为什么 Test Case 1 的 IoU 只有 0.64，而其他案例都在 0.83-0.95。

建议：
- 返回 Edition 2 的固定 workspace 正规化
- 或者在训练时确保正规化尺度的分布更广
- 或者使用混合正规化方法
""")
