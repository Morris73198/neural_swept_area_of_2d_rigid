"""
運動參數敏感度測試 - Edition 7
分析不同運動幅度對預測準確度的影響

測試條件（固定）：
- 幾何形狀：不對稱凹多邊形（訓練時未見過）
- 物體尺度：標準尺度 (scale = 1.0)
- 分三組測試：純平移、純旋轉、複合運動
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
STANDARD_SCALE = 1.0  # 物體縮放因子

# 世界座標到像素的轉換係數
WORLD_TO_PIXEL = (IMAGE_SIZE - 1) / WORKSPACE_MAX  # ≈ 0.1814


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


def create_translation_levels():
    """純平移測試等級（700×700 workspace 中的平移距離）"""
    levels = []
    
    # 小幅平移 (50 ~ 200 workspace units)
    translations_small = np.linspace(50, 200, 3)
    levels.append(("小幅", translations_small, 50, 200))
    
    # 中幅平移 (200 ~ 400 workspace units)
    translations_medium = np.linspace(200, 400, 3)
    levels.append(("中幅", translations_medium, 200, 400))
    
    # 大幅平移 (400 ~ 600 workspace units)
    translations_large = np.linspace(400, 600, 3)
    levels.append(("大幅", translations_large, 400, 600))
    
    return levels


def create_rotation_levels():
    """純旋轉測試等級"""
    levels = []
    
    # 小幅旋轉 (π/6 ~ π/4)
    rotations_small = np.linspace(np.pi/6, np.pi/4, 3)
    levels.append(("小幅", rotations_small, "π/6~π/4"))
    
    # 中幅旋轉 (π/3 ~ π/2)
    rotations_medium = np.linspace(np.pi/3, np.pi/2, 3)
    levels.append(("中幅", rotations_medium, "π/3~π/2"))
    
    # 大幅旋轉 (2π/3 ~ π)
    rotations_large = np.linspace(2*np.pi/3, np.pi, 3)
    levels.append(("大幅", rotations_large, "2π/3~π"))
    
    return levels


def create_combined_levels():
    """複合運動測試等級（700×700 workspace 中的平移距離 + 旋轉）"""
    levels = []
    
    # 小幅複合 (50~200 workspace units + π/6~π/4)
    trans_small = np.linspace(50, 200, 2)
    rot_small = np.linspace(np.pi/6, np.pi/4, 2)
    levels.append(("小幅複合", trans_small, rot_small, 50, 200, "π/6~π/4"))
    
    # 中幅複合 (200~400 workspace units + π/3~π/2)
    trans_medium = np.linspace(200, 400, 2)
    rot_medium = np.linspace(np.pi/3, np.pi/2, 2)
    levels.append(("中幅複合", trans_medium, rot_medium, 200, 400, "π/3~π/2"))
    
    # 大幅複合 (400~600 workspace units + 2π/3~π)
    trans_large = np.linspace(400, 600, 2)
    rot_large = np.linspace(2*np.pi/3, np.pi, 2)
    levels.append(("大幅複合", trans_large, rot_large, 400, 600, "2π/3~π"))
    
    return levels


def run_translation_tests(tester, output_dir):
    """執行純平移測試"""
    
    print("\n" + "=" * 100)
    print("表 2a：純平移測試結果（Δθ = 0）")
    print("=" * 100)
    
    shape_vertices = get_concave_asymmetric_shape(scale=STANDARD_SCALE)
    levels = create_translation_levels()
    all_results = []
    level_results = {}
    
    for level_idx, (level_name, translations, min_px, max_px) in enumerate(levels, 1):
        print(f"\n{'>' * 100}")
        print(f"測試 {level_idx}/3: 純平移 - {level_name}幅 ({min_px}~{max_px} pixels)")
        print(f"{'>' * 100}")
        
        level_results[level_name] = []
        
        for trans_idx, translation in enumerate(translations, 1):
            # translation 是 700×700 workspace 中的平移距離
            translation_px = translation * WORLD_TO_PIXEL
            
            # 45° 方向平移
            delta_x = translation / np.sqrt(2)
            delta_y = translation / np.sqrt(2)
            
            start_x = WORKSPACE_MAX / 2 - delta_x / 2
            start_y = WORKSPACE_MAX / 2 - delta_y / 2
            start_theta = 0.0
            
            end_x = start_x + delta_x
            end_y = start_y + delta_y
            end_theta = start_theta  # 無旋轉
            
            start_config = Config(start_x, start_y, start_theta)
            end_config = Config(end_x, end_y, end_theta)
            
            shape_name = f"純平移_{level_name}_{trans_idx}"
            
            print(f"  [{trans_idx}/{len(translations)}] 平移量 = {translation:.1f} workspace units ≈ {translation_px:.1f} pixels")
            
            result = tester.test_single_case(
                shape_vertices=shape_vertices,
                start_config=start_config,
                end_config=end_config,
                shape_name=shape_name,
                save_path=os.path.join(output_dir, f'01_pure_translation_{level_idx:02d}_{level_name}_{trans_idx}.png')
            )
            
            result['translation'] = translation
            result['translation_px'] = translation_px
            result['level_name'] = level_name
            result['motion_type'] = '純平移'
            
            all_results.append(result)
            level_results[level_name].append(result)
            
            print(f"    IoU: {result['metrics']['iou']:.4f}, Precision: {result['metrics']['precision']:.4f}, Recall: {result['metrics']['recall']:.4f}, F1: {result['metrics']['f1']:.4f}")
    
    return all_results, level_results


def run_rotation_tests(tester, output_dir):
    """執行純旋轉測試"""
    
    print("\n" + "=" * 100)
    print("表 2b：純旋轉測試結果（Δx = Δy = 0）")
    print("=" * 100)
    
    shape_vertices = get_concave_asymmetric_shape(scale=STANDARD_SCALE)
    levels = create_rotation_levels()
    all_results = []
    level_results = {}
    
    for level_idx, (level_name, rotations, rot_label) in enumerate(levels, 1):
        print(f"\n{'>' * 100}")
        print(f"測試 {level_idx}/3: 純旋轉 - {level_name}幅 ({rot_label})")
        print(f"{'>' * 100}")
        
        level_results[level_name] = []
        
        for rot_idx, rotation in enumerate(rotations, 1):
            start_x = WORKSPACE_MAX / 2
            start_y = WORKSPACE_MAX / 2
            start_theta = 0.0
            
            end_x = start_x  # 無平移
            end_y = start_y
            end_theta = start_theta + rotation
            
            start_config = Config(start_x, start_y, start_theta)
            end_config = Config(end_x, end_y, end_theta)
            
            shape_name = f"純旋轉_{level_name}_{rot_idx}"
            
            print(f"  [{rot_idx}/{len(rotations)}] 旋轉量 = {rotation:.4f} rad ({np.degrees(rotation):.1f}°)")
            
            result = tester.test_single_case(
                shape_vertices=shape_vertices,
                start_config=start_config,
                end_config=end_config,
                shape_name=shape_name,
                save_path=os.path.join(output_dir, f'02_pure_rotation_{level_idx:02d}_{level_name}_{rot_idx}.png')
            )
            
            result['rotation'] = rotation
            result['rotation_deg'] = np.degrees(rotation)
            result['level_name'] = level_name
            result['motion_type'] = '純旋轉'
            
            all_results.append(result)
            level_results[level_name].append(result)
            
            print(f"    IoU: {result['metrics']['iou']:.4f}, Precision: {result['metrics']['precision']:.4f}, Recall: {result['metrics']['recall']:.4f}, F1: {result['metrics']['f1']:.4f}")
    
    return all_results, level_results


def run_combined_tests(tester, output_dir):
    """執行複合運動測試"""
    
    print("\n" + "=" * 100)
    print("表 3c：複合運動測試結果")
    print("=" * 100)
    
    shape_vertices = get_concave_asymmetric_shape(scale=STANDARD_SCALE)
    levels = create_combined_levels()
    all_results = []
    level_results = {}
    
    for level_idx, (level_name, translations, rotations, min_px, max_px, rot_label) in enumerate(levels, 1):
        print(f"\n{'>' * 100}")
        print(f"測試 {level_idx}/3: {level_name} (平移: {min_px}~{max_px} pixels, 旋轉: {rot_label})")
        print(f"{'>' * 100}")
        
        level_results[level_name] = []
        test_idx = 0
        
        for trans_idx, translation in enumerate(translations):
            for rot_idx, rotation in enumerate(rotations):
                test_idx += 1
                # translation 是 700×700 workspace 中的平移距離
                translation_px = translation * WORLD_TO_PIXEL
                
                # 45° 方向平移
                delta_x = translation / np.sqrt(2)
                delta_y = translation / np.sqrt(2)
                
                start_x = WORKSPACE_MAX / 2 - delta_x / 2
                start_y = WORKSPACE_MAX / 2 - delta_y / 2
                start_theta = 0.0
                
                end_x = start_x + delta_x
                end_y = start_y + delta_y
                end_theta = start_theta + rotation
                
                start_config = Config(start_x, start_y, start_theta)
                end_config = Config(end_x, end_y, end_theta)
                
                shape_name = f"複合運動_{level_name}_{test_idx}"
                
                print(f"  [{test_idx}] 平移 = {translation:.1f} workspace units ≈ {translation_px:.1f} pixels + 旋轉 {np.degrees(rotation):.1f}°")
                
                result = tester.test_single_case(
                    shape_vertices=shape_vertices,
                    start_config=start_config,
                    end_config=end_config,
                    shape_name=shape_name,
                    save_path=os.path.join(output_dir, f'03_combined_{level_idx:02d}_{level_name}_{test_idx}.png')
                )
                
                result['translation'] = translation
                result['translation_px'] = translation_px
                result['rotation'] = rotation
                result['rotation_deg'] = np.degrees(rotation)
                result['level_name'] = level_name
                result['motion_type'] = '複合運動'
                
                all_results.append(result)
                level_results[level_name].append(result)
                
                print(f"    IoU: {result['metrics']['iou']:.4f}, Precision: {result['metrics']['precision']:.4f}, Recall: {result['metrics']['recall']:.4f}, F1: {result['metrics']['f1']:.4f}")
    
    return all_results, level_results


def run_motion_sensitivity_tests():
    """執行運動參數敏感度測試"""
    
    print("\n" + "=" * 100)
    print("運動參數敏感度測試 - Edition 7")
    print("分析不同運動幅度對預測準確度的影響")
    print("=" * 100)
    
    # 配置
    MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'best_model_ed7.pth')
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'motion_sensitivity_results_a3')
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(f"\n模型路徑: {MODEL_PATH}")
    print(f"裝置: {DEVICE}")
    print(f"輸出目錄: {OUTPUT_DIR}")
    
    # 顯示固定測試參數
    print(f"\n{'=' * 100}")
    print("固定測試參數（確保公平比較）：")
    print(f"  - 幾何形狀: 不對稱凹多邊形（訓練時未見過）")
    print(f"  - 物體尺度: 標準尺度 (scale = {STANDARD_SCALE})")
    print(f"  - 測試方式: 純平移 / 純旋轉 / 複合運動")
    print(f"{'=' * 100}")
    
    # 初始化測試器
    tester = GeneralizationTester(MODEL_PATH, DEVICE, WORKSPACE_MAX)
    
    # 執行三組測試
    trans_results, trans_levels = run_translation_tests(tester, OUTPUT_DIR)
    rot_results, rot_levels = run_rotation_tests(tester, OUTPUT_DIR)
    combined_results, combined_levels = run_combined_tests(tester, OUTPUT_DIR)
    
    # 匯總所有結果
    all_results = trans_results + rot_results + combined_results
    all_levels = {**trans_levels, **rot_levels, **combined_levels}
    
    # ==================== 匯總結果 ====================
    print("\n" + "=" * 120)
    print("完整測試結果匯總")
    print("=" * 120)
    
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
    
    # 計算各等級的平均值
    level_stats = {}
    for level_name, results in all_levels.items():
        metrics_list = [r['metrics'] for r in results]
        
        avg_iou = np.mean([m['iou'] for m in metrics_list])
        avg_prec = np.mean([m['precision'] for m in metrics_list])
        avg_recall = np.mean([m['recall'] for m in metrics_list])
        avg_f1 = np.mean([m['f1'] for m in metrics_list])
        
        level_stats[level_name] = {
            'iou': float(avg_iou),
            'precision': float(avg_prec),
            'recall': float(avg_recall),
            'f1': float(avg_f1),
            'count': len(results)
        }
    
    # 打印結果表格
    print("\n【純平移測試結果】")
    print(f"{'平移等級':<15} {'平移量(pixels)':<18} {'IoU':<10} {'Precision':<12} {'Recall':<10} {'F1 Score':<10}")
    print("-" * 85)
    for level_name in ["小幅", "中幅", "大幅"]:
        if level_name in level_stats:
            stats = level_stats[level_name]
            print(f"{level_name:<15} {'':<18} {stats['iou']:<10.4f} {stats['precision']:<12.4f} {stats['recall']:<10.4f} {stats['f1']:<10.4f}")
    
    print("\n【純旋轉測試結果】")
    print(f"{'旋轉等級':<15} {'旋轉量 (rad)':<18} {'IoU':<10} {'Precision':<12} {'Recall':<10} {'F1 Score':<10}")
    print("-" * 85)
    for level_name in ["小幅", "中幅", "大幅"]:
        if level_name in level_stats:
            stats = level_stats[level_name]
            print(f"{level_name:<15} {'':<18} {stats['iou']:<10.4f} {stats['precision']:<12.4f} {stats['recall']:<10.4f} {stats['f1']:<10.4f}")
    
    print("\n【複合運動測試結果】")
    print(f"{'運動等級':<20} {'平移量(pixels)':<18} {'旋轉量(rad)':<18} {'IoU':<10} {'Precision':<12} {'Recall':<10} {'F1 Score':<10}")
    print("-" * 108)
    for level_name in ["小幅複合", "中幅複合", "大幅複合"]:
        if level_name in level_stats:
            stats = level_stats[level_name]
            print(f"{level_name:<20} {'':<18} {'':<18} {stats['iou']:<10.4f} {stats['precision']:<12.4f} {stats['recall']:<10.4f} {stats['f1']:<10.4f}")
    
    # 全體平均
    all_metrics = [r['metrics'] for r in all_results]
    avg_iou_all = np.mean([m['iou'] for m in all_metrics])
    avg_prec_all = np.mean([m['precision'] for m in all_metrics])
    avg_recall_all = np.mean([m['recall'] for m in all_metrics])
    avg_f1_all = np.mean([m['f1'] for m in all_metrics])
    
    print("\n" + "-" * 108)
    print(f"{'全部測試平均':<20} {'':<18} {'':<18} {avg_iou_all:<10.4f} {avg_prec_all:<12.4f} {avg_recall_all:<10.4f} {avg_f1_all:<10.4f}")
    
    # ==================== 分析 ====================
    print("\n" + "=" * 120)
    print("敏感度分析")
    print("=" * 120)
    
    # 純平移敏感度
    print("\n【純平移敏感度】")
    trans_small = level_stats.get("小幅", {}).get('iou', 0)
    trans_large = level_stats.get("大幅", {}).get('iou', 0)
    trans_sensitivity = abs(trans_large - trans_small)
    print(f"  小幅 IoU: {trans_small:.4f}")
    print(f"  大幅 IoU: {trans_large:.4f}")
    print(f"  敏感度 (差距): {trans_sensitivity:.4f}")
    
    # 純旋轉敏感度
    print("\n【純旋轉敏感度】")
    rot_small = level_stats.get("小幅", {}).get('iou', 0)
    rot_large = level_stats.get("大幅", {}).get('iou', 0)
    rot_sensitivity = abs(rot_large - rot_small)
    print(f"  小幅 IoU: {rot_small:.4f}")
    print(f"  大幅 IoU: {rot_large:.4f}")
    print(f"  敏感度 (差距): {rot_sensitivity:.4f}")
    
    # 複合運動敏感度
    print("\n【複合運動敏感度】")
    comb_small = level_stats.get("小幅複合", {}).get('iou', 0)
    comb_large = level_stats.get("大幅複合", {}).get('iou', 0)
    comb_sensitivity = abs(comb_large - comb_small)
    print(f"  小幅複合 IoU: {comb_small:.4f}")
    print(f"  大幅複合 IoU: {comb_large:.4f}")
    print(f"  敏感度 (差距): {comb_sensitivity:.4f}")
    
    # 保存詳細結果
    results_file = os.path.join(OUTPUT_DIR, f'motion_sensitivity_results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json')
    results_data = {
        'timestamp': datetime.now().isoformat(),
        'test_parameters': {
            'shape': '不對稱凹多邊形',
            'standard_scale': STANDARD_SCALE,
            'standard_shape_size': float(STANDARD_SHAPE_SIZE)
        },
        'level_statistics': level_stats,
        'overall_statistics': {
            'avg_iou': float(avg_iou_all),
            'avg_precision': float(avg_prec_all),
            'avg_recall': float(avg_recall_all),
            'avg_f1': float(avg_f1_all),
            'total_tests': len(all_results)
        },
        'sensitivity_analysis': {
            'translation_sensitivity': float(trans_sensitivity),
            'rotation_sensitivity': float(rot_sensitivity),
            'combined_sensitivity': float(comb_sensitivity)
        }
    }
    
    with open(results_file, 'w') as f:
        json.dump(results_data, f, indent=2)
    
    print(f"\n所有測試結果已保存到: {OUTPUT_DIR}/")
    print(f"詳細統計已保存到: {results_file}")
    print("=" * 120 + "\n")
    
    return all_results, level_stats


if __name__ == '__main__':
    run_motion_sensitivity_tests()
