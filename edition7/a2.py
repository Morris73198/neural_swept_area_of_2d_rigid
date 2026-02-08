"""
物體尺度泛化能力測試 - Edition 7
測試不同物體縮放因子下的 IoU, Precision, Recall, F1 Score

測試條件（固定）：
- 幾何形狀：不對稱凹多邊形（訓練時未見過）
- 運動參數：複合運動（平移 1.0 倍物體尺寸、旋轉 π/3）
- 僅改變物體的縮放因子（0.1 ~ 10.0）
"""

import torch
import numpy as np
import os
import sys
import json
from datetime import datetime

# 確保可以 import 同目錄的模組
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from t_ed7 import (
    Config, Polygon, GroundTruthGenerator, DynamicScalingHelper,
    ModelTester, GeneralizationTester
)

# ==================== 固定測試參數 ====================
IMAGE_SIZE = 128
WORKSPACE_MAX = 700.0
TARGET_OBJECT_RATIO = 0.6  # 物體佔圖像比例

# 標準尺度形狀的特徵尺寸
STANDARD_SHAPE_SIZE = 80.0  # 世界座標單位

# 固定運動參數
TRANSLATION_RATIO = 1.0  # 平移距離 / 形狀尺寸
ROTATION_RAD = np.pi / 3  # π/3 (60度)


def get_concave_asymmetric_shape(scale: float = 1.0):
    """
    生成不對稱凹多邊形（標準尺度 scale = 1.0）
    
    Args:
        scale: 縮放因子
    
    Returns:
        縮放後的頂點列表
    """
    s = STANDARD_SHAPE_SIZE / 2 * scale
    vertices = [
        (-s, -s*0.75), (-s, s*0.75), (-s*0.25, s*0.75),
        (-s*0.25, s*0.25), (s*0.5, s*0.25), (s*0.5, s*0.75),
        (s, s*0.75), (s, -s*0.75), (s*0.25, -s*0.75),
        (s*0.25, -s*0.25), (-s*0.5, -s*0.25), (-s*0.5, -s*0.75)
    ]
    return vertices


def create_scale_levels():
    """
    定義測試尺度等級
    
    返回 (尺度等級名稱, 縮放因子列表, 是否訓練時見過)
    """
    scale_levels = []
    
    # 極端小尺度 (0.1 ~ 0.25) - 訓練時未見過
    extreme_small = np.linspace(0.1, 0.25, 3)
    scale_levels.append(("極端小尺度", extreme_small, False))
    
    # 小尺度 (0.3 ~ 0.6) - 訓練時部分見過
    small = np.linspace(0.3, 0.6, 3)
    scale_levels.append(("小尺度", small, "部分"))
    
    # 標準尺度 (0.8 ~ 1.2) - 訓練時見過
    standard = np.linspace(0.8, 1.2, 3)
    scale_levels.append(("標準尺度", standard, True))
    
    # 大尺度 (1.5 ~ 4.0) - 訓練時部分見過
    large = np.linspace(1.5, 4.0, 3)
    scale_levels.append(("大尺度", large, "部分"))
    
    # 極端大尺度 (5.0 ~ 10.0) - 訓練時未見過
    extreme_large = np.linspace(5.0, 10.0, 3)
    scale_levels.append(("極端大尺度", extreme_large, False))
    
    return scale_levels


def run_scale_tests():
    """執行所有尺度測試"""
    
    print("\n" + "=" * 80)
    print("物體尺度泛化能力測試 - Edition 7")
    print("測試 IoU, Precision, Recall, F1 Score")
    print("=" * 80)
    
    # 配置
    MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'best_model_ed7.pth')
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'scale_test_results_a2')
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(f"\n模型路徑: {MODEL_PATH}")
    print(f"裝置: {DEVICE}")
    print(f"輸出目錄: {OUTPUT_DIR}")
    
    # 顯示固定測試參數
    print(f"\n{'=' * 80}")
    print("固定測試參數（確保公平比較）：")
    print(f"  - 幾何形狀: 不對稱凹多邊形（訓練時未見過）")
    print(f"  - 標準尺寸: {STANDARD_SHAPE_SIZE:.0f} 世界座標單位")
    print(f"  - 平移距離: {TRANSLATION_RATIO:.1f}x 物體尺寸")
    print(f"  - 旋轉角度: π/3 ({np.degrees(ROTATION_RAD):.0f}°)")
    print(f"  - 僅改變: 物體縮放因子（0.1 ~ 10.0）")
    print(f"{'=' * 80}")
    
    # 初始化測試器
    tester = GeneralizationTester(MODEL_PATH, DEVICE, WORKSPACE_MAX)
    
    # 獲取尺度等級
    scale_levels = create_scale_levels()
    
    # 儲存結果
    all_results = []
    level_results = {}
    
    # 運動配置參數（固定）
    start_theta = 0.0
    end_theta = start_theta + ROTATION_RAD
    
    # 遍歷每個尺度等級
    for level_idx, (level_name, scales, seen_in_training) in enumerate(scale_levels, 1):
        print(f"\n{'>' * 80}")
        print(f"測試 {level_idx}/{len(scale_levels)}: {level_name}")
        print(f"訓練時見過: {seen_in_training}")
        print(f"縮放因子: {scales}")
        print(f"{'>' * 80}")
        
        level_results[level_name] = []
        
        # 遍歷該等級中的每個縮放因子
        for scale_idx, scale in enumerate(scales, 1):
            # 生成該尺度的形狀
            shape_vertices = get_concave_asymmetric_shape(scale=scale)
            
            # 計算該尺度下的運動距離
            shape_size = STANDARD_SHAPE_SIZE * scale
            translation_distance = shape_size * TRANSLATION_RATIO
            delta_x = translation_distance / np.sqrt(2)
            delta_y = translation_distance / np.sqrt(2)
            
            # 設定起始和終止位置
            start_x = WORKSPACE_MAX / 2 - delta_x / 2
            start_y = WORKSPACE_MAX / 2 - delta_y / 2
            
            end_x = start_x + delta_x
            end_y = start_y + delta_y
            
            start_config = Config(start_x, start_y, start_theta)
            end_config = Config(end_x, end_y, end_theta)
            
            shape_name = f"{level_name}_scale_{scale:.2f}"
            
            print(f"\n  [{scale_idx}/{len(scales)}] 縮放因子 = {scale:.2f}")
            print(f"    形狀尺寸: {shape_size:.1f} 世界座標單位")
            print(f"    平移距離: {translation_distance:.1f} 世界座標單位")
            print(f"    位置: ({start_x:.1f}, {start_y:.1f}) → ({end_x:.1f}, {end_y:.1f})")
            
            # 執行測試
            result = tester.test_single_case(
                shape_vertices=shape_vertices,
                start_config=start_config,
                end_config=end_config,
                shape_name=shape_name,
                save_path=os.path.join(OUTPUT_DIR, f'{level_idx:02d}_{level_name.replace(" ", "_")}_{scale_idx:02d}_scale_{scale:.2f}.png')
            )
            
            # 添加尺度和訓練標記
            result['scale'] = scale
            result['seen_in_training'] = seen_in_training
            result['level_name'] = level_name
            
            all_results.append(result)
            level_results[level_name].append(result)
            
            print(f"    IoU: {result['metrics']['iou']:.4f}, Precision: {result['metrics']['precision']:.4f}, Recall: {result['metrics']['recall']:.4f}, F1: {result['metrics']['f1']:.4f}")
    
    # ==================== 匯總結果 ====================
    print("\n" + "=" * 100)
    print("測試結果匯總")
    print("=" * 100)
    
    # 表頭
    print(f"\n{'尺度等級':<15} {'縮放因子':<12} {'見過':<8} {'IoU':<10} {'Precision':<12} {'Recall':<10} {'F1 Score':<10}")
    print("-" * 87)
    
    # 按尺度等級組織輸出
    for level_name, level_scales, _ in scale_levels:
        if level_name in level_results:
            for result in level_results[level_name]:
                m = result['metrics']
                seen_str = str(result['seen_in_training']) if result['seen_in_training'] in [True, False] else result['seen_in_training']
                print(f"{result['level_name']:<15} {result['scale']:<12.2f} {seen_str:<8} {m['iou']:<10.4f} {m['precision']:<12.4f} {m['recall']:<10.4f} {m['f1']:<10.4f}")
    
    print("-" * 87)
    
    # 計算每個尺度等級的平均值
    print("\n【尺度等級平均值】")
    print("-" * 87)
    
    level_stats = {}
    for level_name, level_scales, seen_in_training in scale_levels:
        if level_name in level_results:
            results = level_results[level_name]
            metrics_list = [r['metrics'] for r in results]
            
            avg_iou = np.mean([m['iou'] for m in metrics_list])
            avg_prec = np.mean([m['precision'] for m in metrics_list])
            avg_recall = np.mean([m['recall'] for m in metrics_list])
            avg_f1 = np.mean([m['f1'] for m in metrics_list])
            
            level_stats[level_name] = {
                'iou': avg_iou,
                'precision': avg_prec,
                'recall': avg_recall,
                'f1': avg_f1,
                'count': len(results)
            }
            
            seen_str = str(seen_in_training) if seen_in_training in [True, False] else seen_in_training
            print(f"{level_name:<15} {'平均':<12} {seen_str:<8} {avg_iou:<10.4f} {avg_prec:<12.4f} {avg_recall:<10.4f} {avg_f1:<10.4f}")
    
    # 全體平均
    all_metrics = [r['metrics'] for r in all_results]
    avg_iou_all = np.mean([m['iou'] for m in all_metrics])
    avg_prec_all = np.mean([m['precision'] for m in all_metrics])
    avg_recall_all = np.mean([m['recall'] for m in all_metrics])
    avg_f1_all = np.mean([m['f1'] for m in all_metrics])
    
    print("-" * 87)
    print(f"{'全部測試':<15} {'--':<12} {'--':<8} {avg_iou_all:<10.4f} {avg_prec_all:<12.4f} {avg_recall_all:<10.4f} {avg_f1_all:<10.4f}")
    
    # ==================== 分析 ====================
    print("\n" + "=" * 100)
    print("分析結果")
    print("=" * 100)
    
    # 檢查尺度穩定性
    print("\n【物體尺度穩定性分析】")
    print("-" * 87)
    
    # 計算各尺度等級之間的性能差異
    extreme_small_stats = level_stats.get("極端小尺度", {})
    extreme_large_stats = level_stats.get("極端大尺度", {})
    standard_stats = level_stats.get("標準尺度", {})
    
    if extreme_small_stats and standard_stats:
        small_iou_diff = standard_stats['iou'] - extreme_small_stats['iou']
        print(f"標準 vs 極端小: IoU 差距 = {small_iou_diff:.4f}")
        if small_iou_diff > 0.1:
            print(f"  → 模型對極端小物體的性能下降顯著（差距 > 0.1）")
        elif small_iou_diff > 0.05:
            print(f"  → 模型對極端小物體有一定性能下降")
        else:
            print(f"  → 模型對極端小物體展現良好的尺度不變性")
    
    if extreme_large_stats and standard_stats:
        large_iou_diff = standard_stats['iou'] - extreme_large_stats['iou']
        print(f"標準 vs 極端大: IoU 差距 = {large_iou_diff:.4f}")
        if large_iou_diff > 0.1:
            print(f"  → 模型對極端大物體的性能下降顯著（差距 > 0.1）")
        elif large_iou_diff > 0.05:
            print(f"  → 模型對極端大物體有一定性能下降")
        else:
            print(f"  → 模型對極端大物體展現良好的尺度不變性")
    
    # 保存詳細結果
    results_file = os.path.join(OUTPUT_DIR, f'scale_test_results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json')
    
    # 轉換 numpy types 為 Python native types
    def convert_to_native(obj):
        if isinstance(obj, dict):
            return {k: convert_to_native(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_native(item) for item in obj]
        elif isinstance(obj, (np.floating, np.integer)):
            return float(obj) if isinstance(obj, np.floating) else int(obj)
        else:
            return obj
    
    # 轉換 level_stats 中的 numpy 類型
    level_stats_converted = convert_to_native(level_stats)
    
    results_data = {
        'timestamp': datetime.now().isoformat(),
        'test_parameters': {
            'shape': '不對稱凹多邊形',
            'standard_size': float(STANDARD_SHAPE_SIZE),
            'translation_ratio': float(TRANSLATION_RATIO),
            'rotation_rad': float(ROTATION_RAD),
            'rotation_deg': float(np.degrees(ROTATION_RAD))
        },
        'level_statistics': level_stats_converted,
        'overall_statistics': {
            'avg_iou': float(avg_iou_all),
            'avg_precision': float(avg_prec_all),
            'avg_recall': float(avg_recall_all),
            'avg_f1': float(avg_f1_all),
            'total_tests': len(all_results)
        }
    }
    
    with open(results_file, 'w') as f:
        json.dump(results_data, f, indent=2)
    
    print(f"\n所有測試結果已保存到: {OUTPUT_DIR}/")
    print(f"詳細統計已保存到: {results_file}")
    print("=" * 100 + "\n")
    
    return all_results, level_stats


if __name__ == '__main__':
    run_scale_tests()
