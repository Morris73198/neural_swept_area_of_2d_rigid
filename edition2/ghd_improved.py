"""
Improved Dataset Generator - Extended Motion Range
改进版数据集生成器 - 扩大运动范围

改进点：
1. 增加 ultra_long 距离类别 (700-900 mm)
2. 扩大 very_long 范围到 700 mm
3. 调整分布权重，增加长距离样本比例
"""

# 将原有的 ghd.py 内容复制过来，只修改运动采样部分
import sys
sys.path.append('/home/morris/swept/edition2')
from ghd import *

class ImprovedDatasetGenerator(HardDatasetGenerator):
    """改进版数据集生成器 - 扩大运动范围"""

    def sample_motion_parameters_stratified(self) -> Tuple[Config, Config, str, int]:
        """
        ⭐ 改进的分层距离采样 - 扩大运动范围

        Returns:
            (start_config, end_config, distance_category, interpolation_steps)
        """
        # 起点：扩大采样范围
        x0 = np.random.uniform(150, 550)
        y0 = np.random.uniform(150, 400)
        theta0 = np.random.uniform(0, 2 * np.pi)
        start_config = Config(x0, y0, theta0)

        # ⭐ 改进的分层距离采样（扩大到 900 mm）
        distance_category = np.random.choice([
            'very_short',  # 0-100
            'short',       # 100-200
            'medium',      # 200-350
            'long',        # 350-500
            'very_long',   # 500-700  ← 从 650 扩大到 700
            'ultra_long'   # 700-900  ← 新增！
        ], p=[0.10, 0.20, 0.30, 0.20, 0.15, 0.05])  # 调整权重，增加长距离比例

        # 根据类别采样距离
        if distance_category == 'very_short':
            distance = np.random.uniform(20, 100)
        elif distance_category == 'short':
            distance = np.random.uniform(100, 200)
        elif distance_category == 'medium':
            distance = np.random.uniform(200, 350)
        elif distance_category == 'long':
            distance = np.random.uniform(350, 500)
        elif distance_category == 'very_long':
            distance = np.random.uniform(500, 700)  # 扩大到 700
        else:  # ultra_long
            distance = np.random.uniform(700, 900)  # 新增超长距离

        # 随机方向
        direction_angle = np.random.uniform(0, 2 * np.pi)
        dx = distance * np.cos(direction_angle)
        dy = distance * np.sin(direction_angle)

        # 计算终点
        x1 = x0 + dx
        y1 = y0 + dy
        theta1 = theta0 + np.random.uniform(-np.pi, np.pi)

        # 确保在 workspace 内
        x1 = np.clip(x1, 100, 600)
        y1 = np.clip(y1, 100, 500)

        end_config = Config(x1, y1, theta1)

        # ⭐ 动态插值步数：根据距离调整（增加最大步数）
        interpolation_steps = max(50, min(400, int(distance / 2.5)))  # 从 300 增加到 400

        return start_config, end_config, distance_category, interpolation_steps


def main():
    """主程式"""
    generator = ImprovedDatasetGenerator(
        image_size=128,
        workspace_min=0.0,
        workspace_max=700.0
    )

    print("=" * 60)
    print("改进版数据集生成 - 扩大运动范围")
    print("=" * 60)
    print("\n改进点:")
    print("1. 新增 ultra_long 距离类别 (700-900 mm)")
    print("2. very_long 扩大到 700 mm")
    print("3. 增加长距离样本比例")
    print("4. 动态插值步数最大值提升到 400")
    print()

    generator.generate_dataset(
        n_samples=20000,
        difficulty_distribution={
            'easy': 0.2,
            'medium': 0.5,
            'hard': 0.3
        },
        save_dir='dataset_improved',
        visualize_every=100,
        use_stratified_sampling=True
    )

    print("\n" + "=" * 60)
    print("改进版数据集生成完成！")
    print("预期效果：")
    print("  - 95th percentile 距离: ~600 mm (原 364 mm)")
    print("  - 最大距离: ~900 mm (原 547 mm)")
    print("  - 应该能处理 Test Case 1 (564 mm)")
    print("=" * 60)


if __name__ == '__main__':
    main()
