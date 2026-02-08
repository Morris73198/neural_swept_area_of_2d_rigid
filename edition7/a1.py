"""
形狀泛化能力測試 - Edition 7
測試各種形狀的 IoU, Precision, Recall, F1 Score
標記是否為訓練時見過的形狀

測試條件（固定）：
- 物體尺度：標準尺度 (scale = 1.0)
- 運動參數：中幅複合運動（平移 150 像素、旋轉 π/3）
- 僅改變物體的幾何形狀
"""

import torch
import numpy as np
import os
import sys

# 確保可以 import 同目錄的模組
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from t_ed7 import (
    Config, Polygon, GroundTruthGenerator, DynamicScalingHelper,
    ModelTester, GeneralizationTester
)

# ==================== 固定測試參數 ====================
# Edition 7 使用動態縮放：物體始終佔據圖像約 60%
# 在動態縮放下，圖像位移有理論上限（約 38 像素）
# 因此改用「相對於形狀尺寸的位移」來定義運動幅度

IMAGE_SIZE = 128
WORKSPACE_MAX = 700.0
TARGET_OBJECT_RATIO = 0.6  # 物體佔圖像比例

# 標準尺度形狀的特徵尺寸
STANDARD_SHAPE_SIZE = 80.0  # mm

# 固定運動參數（中幅複合運動）
# 平移距離 = 形狀尺寸的 1.0 倍
TRANSLATION_RATIO = 1.0  # 平移距離 / 形狀尺寸
TRANSLATION_WORLD = STANDARD_SHAPE_SIZE * TRANSLATION_RATIO  # 240 mm

# 旋轉角度
ROTATION_RAD = np.pi / 3  # π/3 (60度)

# 分解為 x, y 方向（45度方向平移）
DELTA_X = TRANSLATION_WORLD / np.sqrt(2)  # ≈ 57 mm
DELTA_Y = TRANSLATION_WORLD / np.sqrt(2)  # ≈ 57 mm

# 計算動態縮放後的預期圖像位移
# 聯合 bbox 大小 ≈ 形狀尺寸 + 平移距離
COMBINED_BBOX_SIZE = STANDARD_SHAPE_SIZE + TRANSLATION_WORLD  # ≈ 160 mm
TARGET_SIZE_PIXELS = IMAGE_SIZE * TARGET_OBJECT_RATIO  # ≈ 77 像素
SCALE_FACTOR = TARGET_SIZE_PIXELS / COMBINED_BBOX_SIZE  # ≈ 0.48
EXPECTED_IMAGE_DISPLACEMENT = TRANSLATION_WORLD * SCALE_FACTOR  # ≈ 38 像素


def create_test_shapes():
    """
    定義測試形狀（標準尺度 scale = 1.0）
    所有形狀的特徵尺寸約為 80mm，確保比較的公平性
    返回 (形狀名稱, 頂點列表, 是否訓練時見過)
    """
    shapes = []
    s = STANDARD_SHAPE_SIZE / 2  # 40mm 半尺寸

    # 1. L 型 - 訓練時見過
    # 特徵尺寸約 80mm
    L_shape = [
        (-s, s), (-s, -s), (s, -s),
        (s, -s/2), (-s/2, -s/2), (-s/2, s)
    ]
    shapes.append(("L 型", L_shape, True))

    # 2. T 型 - 訓練時見過
    # 特徵尺寸約 80mm
    T_shape = [
        (-s, s/2), (-s, s), (s, s), (s, s/2),      # 頂部橫條
        (s/4, s/2), (s/4, -s), (-s/4, -s), (-s/4, s/2)  # 垂直部分
    ]
    shapes.append(("T 型", T_shape, True))

    # 3. 矩形 - 訓練時見過
    # 特徵尺寸約 80mm (長寬比 1.6:1)
    rectangle = [
        (-s, -s*0.625), (-s, s*0.625), (s, s*0.625), (s, -s*0.625)
    ]
    shapes.append(("矩形", rectangle, True))

    # 4. 三角形 - 訓練時見過
    # 等邊三角形，特徵尺寸約 80mm
    triangle = [
        (0, s*0.866), (-s, -s*0.5), (s, -s*0.5)
    ]
    shapes.append(("三角形", triangle, True))

    # 5. 正六邊形 - 訓練時未見過
    # 特徵尺寸約 80mm（外接圓直徑）
    hexagon = []
    for i in range(6):
        angle = i * np.pi / 3
        x = s * np.cos(angle)
        y = s * np.sin(angle)
        hexagon.append((x, y))
    shapes.append(("正六邊形", hexagon, False))

    # 6. 不對稱凹多邊形 - 訓練時未見過
    # 特徵尺寸約 80mm
    concave_asymmetric = [
        (-s, -s*0.75), (-s, s*0.75), (-s*0.25, s*0.75),
        (-s*0.25, s*0.25), (s*0.5, s*0.25), (s*0.5, s*0.75),
        (s, s*0.75), (s, -s*0.75), (s*0.25, -s*0.75),
        (s*0.25, -s*0.25), (-s*0.5, -s*0.25), (-s*0.5, -s*0.75)
    ]
    shapes.append(("不對稱凹多邊形", concave_asymmetric, False))

    # 7. 細長矩形 (10:1) - 訓練時見過
    # 長度 80mm，寬度 8mm，長寬比 10:1
    thin_w = s / 5  # 8mm
    thin_rectangle_10_1 = [
        (-s, -thin_w), (-s, thin_w), (s, thin_w), (s, -thin_w)
    ]
    shapes.append(("細長矩形 (10:1)", thin_rectangle_10_1, True))

    return shapes


def run_shape_tests():
    """執行所有形狀測試"""

    print("\n" + "=" * 70)
    print("形狀泛化能力測試 - Edition 7")
    print("測試 IoU, Precision, Recall, F1 Score")
    print("=" * 70)

    # 配置
    MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'best_model_ed7.pth')
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'shape_test_results_a1')

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"\n模型路徑: {MODEL_PATH}")
    print(f"裝置: {DEVICE}")
    print(f"輸出目錄: {OUTPUT_DIR}")

    # 顯示固定測試參數
    print(f"\n{'=' * 70}")
    print("固定測試參數（確保公平比較）：")
    print(f"  - 物體尺度: 標準尺度 (scale = 1.0)")
    print(f"  - 形狀特徵尺寸: {STANDARD_SHAPE_SIZE:.0f} mm")
    print(f"  - 平移距離: {TRANSLATION_WORLD:.0f} mm ({TRANSLATION_RATIO:.0f}x 形狀尺寸)")
    print(f"  - 旋轉角度: π/3 ({np.degrees(ROTATION_RAD):.0f}°)")
    print(f"  - 動態縮放後預期圖像位移: ≈ {EXPECTED_IMAGE_DISPLACEMENT:.0f} 像素")
    print(f"{'=' * 70}")

    # 初始化測試器
    tester = GeneralizationTester(MODEL_PATH, DEVICE, WORKSPACE_MAX)

    # 獲取測試形狀
    shapes = create_test_shapes()

    # 儲存結果
    results = []

    # 固定運動參數：中幅複合運動（平移 150 像素、旋轉 π/3）
    # 起始位置在 workspace 中心偏左下
    start_x = WORKSPACE_MAX / 2 - DELTA_X / 2
    start_y = WORKSPACE_MAX / 2 - DELTA_Y / 2
    start_theta = 0.0

    # 終止位置
    end_x = start_x + DELTA_X
    end_y = start_y + DELTA_Y
    end_theta = start_theta + ROTATION_RAD

    start_config = Config(start_x, start_y, start_theta)
    end_config = Config(end_x, end_y, end_theta)

    print(f"\n運動配置:")
    print(f"  起始: ({start_x:.1f}, {start_y:.1f}, {np.degrees(start_theta):.1f}°)")
    print(f"  終止: ({end_x:.1f}, {end_y:.1f}, {np.degrees(end_theta):.1f}°)")

    # 測試每個形狀
    for idx, (shape_name, vertices, seen_in_training) in enumerate(shapes, 1):
        print(f"\n{'>' * 50}")
        print(f"測試 {idx}/{len(shapes)}: {shape_name}")
        print(f"訓練時見過: {'是' if seen_in_training else '否'}")
        print(f"{'>' * 50}")

        # 執行測試（使用固定的運動參數）
        result = tester.test_single_case(
            shape_vertices=vertices,
            start_config=start_config,
            end_config=end_config,
            shape_name=shape_name,
            save_path=os.path.join(OUTPUT_DIR, f'test_{idx:02d}_{shape_name.replace(" ", "_").replace(":", "_")}.png')
        )

        # 添加訓練標記
        result['seen_in_training'] = seen_in_training
        results.append(result)

    # ==================== 匯總結果 ====================
    print("\n" + "=" * 90)
    print("測試結果匯總")
    print("=" * 90)

    # 表頭
    print(f"\n{'形狀':<20} {'見過':<6} {'IoU':<10} {'Precision':<12} {'Recall':<10} {'F1 Score':<10}")
    print("-" * 78)

    # 分類存儲
    seen_results = []
    unseen_results = []

    for r in results:
        m = r['metrics']
        seen = r['seen_in_training']
        seen_str = "是" if seen else "否"

        print(f"{r['shape_name']:<20} {seen_str:<6} {m['iou']:<10.4f} {m['precision']:<12.4f} {m['recall']:<10.4f} {m['f1']:<10.4f}")

        if seen:
            seen_results.append(m)
        else:
            unseen_results.append(m)

    print("-" * 78)

    # 計算平均值 - 見過的形狀
    if seen_results:
        avg_iou_seen = np.mean([m['iou'] for m in seen_results])
        avg_prec_seen = np.mean([m['precision'] for m in seen_results])
        avg_recall_seen = np.mean([m['recall'] for m in seen_results])
        avg_f1_seen = np.mean([m['f1'] for m in seen_results])
        print(f"{'見過形狀平均':<20} {'--':<6} {avg_iou_seen:<10.4f} {avg_prec_seen:<12.4f} {avg_recall_seen:<10.4f} {avg_f1_seen:<10.4f}")

    # 計算平均值 - 未見過的形狀
    if unseen_results:
        avg_iou_unseen = np.mean([m['iou'] for m in unseen_results])
        avg_prec_unseen = np.mean([m['precision'] for m in unseen_results])
        avg_recall_unseen = np.mean([m['recall'] for m in unseen_results])
        avg_f1_unseen = np.mean([m['f1'] for m in unseen_results])
        print(f"{'未見過形狀平均':<20} {'--':<6} {avg_iou_unseen:<10.4f} {avg_prec_unseen:<12.4f} {avg_recall_unseen:<10.4f} {avg_f1_unseen:<10.4f}")

    # 全部平均
    all_metrics = [r['metrics'] for r in results]
    avg_iou_all = np.mean([m['iou'] for m in all_metrics])
    avg_prec_all = np.mean([m['precision'] for m in all_metrics])
    avg_recall_all = np.mean([m['recall'] for m in all_metrics])
    avg_f1_all = np.mean([m['f1'] for m in all_metrics])
    print("-" * 78)
    print(f"{'全部形狀平均':<20} {'--':<6} {avg_iou_all:<10.4f} {avg_prec_all:<12.4f} {avg_recall_all:<10.4f} {avg_f1_all:<10.4f}")

    # ==================== 結論 ====================
    print("\n" + "=" * 90)
    print("結論")
    print("=" * 90)

    if seen_results and unseen_results:
        iou_diff = avg_iou_seen - avg_iou_unseen
        print(f"\n見過形狀 vs 未見過形狀 IoU 差距: {iou_diff:.4f}")

        if iou_diff > 0.1:
            print("模型對未見過的形狀泛化能力較弱，IoU 差距超過 0.1")
        elif iou_diff > 0.05:
            print("模型對未見過的形狀有一定泛化能力，但仍有改進空間")
        else:
            print("模型對未見過的形狀展現出良好的泛化能力")

    print(f"\n所有測試結果已保存到: {OUTPUT_DIR}/")
    print("=" * 90 + "\n")

    return results


if __name__ == '__main__':
    run_shape_tests()
