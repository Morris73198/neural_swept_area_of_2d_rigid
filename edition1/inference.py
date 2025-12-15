"""
Swept Area Neural Network Inference Script
使用訓練好的模型預測 swept area

用法：
1. 從資料集預測
2. 從自定義輸入預測
3. 批量預測
"""

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
from train_swept_area_net import SweptAreaNet, SweptAreaDataset, calculate_iou


class SweptAreaPredictor:
    """Swept Area 預測器"""

    def __init__(self, model_path='best_model.pth', device='cuda'):
        """
        初始化預測器

        Args:
            model_path: 模型檔案路徑
            device: 'cuda' 或 'cpu'
        """
        self.device = device if torch.cuda.is_available() else 'cpu'

        # 載入模型
        print(f"Loading model from {model_path}...")
        self.model = SweptAreaNet(in_channels=2).to(self.device)

        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        print(f"Model loaded successfully!")
        print(f"  - Epoch: {checkpoint['epoch']}")
        print(f"  - Validation IoU: {checkpoint['val_iou']:.4f}")
        print(f"  - Validation Loss: {checkpoint['val_loss']:.4f}")
        print(f"  - Device: {self.device}")

    def predict(self, start_mask, end_mask, delta_pose):
        """
        預測 swept area

        Args:
            start_mask: 起點 mask，形狀 [H, W]，numpy array
            end_mask: 終點 mask，形狀 [H, W]，numpy array
            delta_pose: 運動參數 [dx, dy, dtheta]，numpy array
                       注意：需要已正規化 (dx/350, dy/350, dtheta/π)

        Returns:
            swept_mask: 預測的 swept area，形狀 [H, W]，numpy array
        """
        with torch.no_grad():
            # 轉換為 tensor
            start_tensor = torch.FloatTensor(start_mask).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
            end_tensor = torch.FloatTensor(end_mask).unsqueeze(0).unsqueeze(0)      # [1, 1, H, W]
            input_tensor = torch.cat([start_tensor, end_tensor], dim=1).to(self.device)  # [1, 2, H, W]

            motion_tensor = torch.FloatTensor(delta_pose).unsqueeze(0).to(self.device)  # [1, 3]

            # 預測
            output = self.model(input_tensor, motion_tensor)

            # 轉回 numpy
            swept_mask = output.squeeze().cpu().numpy()

        return swept_mask

    def predict_from_dataset(self, dataset, index):
        """
        從資料集預測

        Args:
            dataset: SweptAreaDataset 實例
            index: 樣本索引

        Returns:
            dict: {
                'prediction': 預測的 swept area,
                'target': ground truth,
                'input': 輸入資料,
                'motion': 運動參數,
                'iou': IoU 分數
            }
        """
        sample = dataset[index]

        start_mask = sample['input'][0].numpy()
        end_mask = sample['input'][1].numpy()
        motion = sample['motion'].numpy()
        target = sample['target'].squeeze().numpy()

        # 預測
        prediction = self.predict(start_mask, end_mask, motion)

        # 計算 IoU
        iou = calculate_iou(
            torch.FloatTensor(prediction).unsqueeze(0).unsqueeze(0),
            torch.FloatTensor(target).unsqueeze(0).unsqueeze(0)
        )

        return {
            'prediction': prediction,
            'target': target,
            'start_mask': start_mask,
            'end_mask': end_mask,
            'motion': motion,
            'iou': iou
        }

    def visualize_prediction(self, start_mask, end_mask, prediction,
                           target=None, motion=None, iou=None,
                           save_path=None, show_title=True):
        """
        可視化預測結果

        Args:
            start_mask: 起點 mask
            end_mask: 終點 mask
            prediction: 預測結果
            target: ground truth (可選)
            motion: 運動參數 (可選)
            iou: IoU 分數 (可選)
            save_path: 儲存路徑 (可選)
            show_title: 是否顯示標題
        """
        n_cols = 4 if target is not None else 3
        fig, axes = plt.subplots(1, n_cols, figsize=(4*n_cols, 4))

        # 起點
        axes[0].imshow(start_mask, cmap='Blues', origin='lower')
        axes[0].set_title('Start Pose', fontsize=12, fontweight='bold')
        axes[0].axis('off')

        # 終點
        axes[1].imshow(end_mask, cmap='Greens', origin='lower')
        title = 'End Pose'
        if motion is not None:
            title += f'\nΔ=({motion[0]:.2f}, {motion[1]:.2f}, {motion[2]:.2f})'
        axes[1].set_title(title, fontsize=12, fontweight='bold')
        axes[1].axis('off')

        # 預測
        axes[2].imshow(prediction, cmap='Reds', origin='lower', vmin=0, vmax=1)
        title = 'Prediction'
        if iou is not None:
            title += f'\nIoU: {iou:.4f}'
        axes[2].set_title(title, fontsize=12, fontweight='bold')
        axes[2].axis('off')

        # Ground Truth (如果有)
        if target is not None:
            axes[3].imshow(target, cmap='Reds', origin='lower', vmin=0, vmax=1)
            axes[3].set_title('Ground Truth', fontsize=12, fontweight='bold')
            axes[3].axis('off')

        if show_title:
            plt.suptitle('Swept Area Prediction', fontsize=16, fontweight='bold')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved visualization to {save_path}")

        plt.close()


def example_1_predict_from_dataset():
    """範例 1: 從資料集預測單個樣本"""
    print("\n" + "="*60)
    print("範例 1: 從資料集預測")
    print("="*60)

    # 初始化預測器
    predictor = SweptAreaPredictor(model_path='best_model.pth', device='cuda')

    # 載入測試集
    test_dataset = SweptAreaDataset('dataset_test_100', split='test')

    # 預測多個樣本
    os.makedirs('inference_results', exist_ok=True)

    n_samples = 10
    indices = np.random.choice(len(test_dataset), n_samples, replace=False)

    print(f"\nPredicting {n_samples} samples from test set...")

    for i, idx in enumerate(indices):
        result = predictor.predict_from_dataset(test_dataset, idx)

        print(f"Sample {i+1}/{n_samples} - IoU: {result['iou']:.4f}")

        # 可視化
        predictor.visualize_prediction(
            result['start_mask'],
            result['end_mask'],
            result['prediction'],
            target=result['target'],
            motion=result['motion'],
            iou=result['iou'],
            save_path=f'inference_results/sample_{i:03d}.png'
        )

    print(f"\n✓ Results saved to inference_results/")


def example_2_predict_custom_input():
    """範例 2: 自定義輸入預測"""
    print("\n" + "="*60)
    print("範例 2: 自定義輸入預測")
    print("="*60)

    # 初始化預測器
    predictor = SweptAreaPredictor(model_path='best_model.pth', device='cuda')

    # 創建自定義輸入（這裡用簡單的矩形示範）
    H, W = 256, 256

    # 起點：中心的矩形
    start_mask = np.zeros((H, W), dtype=np.float32)
    start_mask[100:150, 100:150] = 1.0

    # 終點：向右平移的矩形
    end_mask = np.zeros((H, W), dtype=np.float32)
    end_mask[100:150, 150:200] = 1.0

    # 運動參數（需要正規化）
    dx = 50 / 350.0  # 正規化後的 x 位移
    dy = 0 / 350.0   # 正規化後的 y 位移
    dtheta = 0 / np.pi  # 正規化後的角度
    delta_pose = np.array([dx, dy, dtheta], dtype=np.float32)

    # 預測
    print("\nPredicting custom input...")
    prediction = predictor.predict(start_mask, end_mask, delta_pose)

    # 可視化
    os.makedirs('inference_results', exist_ok=True)
    predictor.visualize_prediction(
        start_mask,
        end_mask,
        prediction,
        motion=delta_pose,
        save_path='inference_results/custom_prediction.png'
    )

    print(f"\n✓ Custom prediction saved to inference_results/custom_prediction.png")


def example_3_batch_prediction():
    """範例 3: 批量預測並統計"""
    print("\n" + "="*60)
    print("範例 3: 批量預測並統計")
    print("="*60)

    # 初始化預測器
    predictor = SweptAreaPredictor(model_path='best_model.pth', device='cuda')

    # 載入測試集
    test_dataset = SweptAreaDataset('dataset_test_100', split='test')

    # 批量預測
    print(f"\nPredicting all {len(test_dataset)} test samples...")

    ious = []
    for i in range(len(test_dataset)):
        result = predictor.predict_from_dataset(test_dataset, i)
        ious.append(result['iou'])

        if (i + 1) % 100 == 0:
            print(f"  Progress: {i+1}/{len(test_dataset)}")

    # 統計
    ious = np.array(ious)
    print("\n" + "="*60)
    print("Test Set Statistics:")
    print("="*60)
    print(f"Total samples: {len(ious)}")
    print(f"Mean IoU:      {np.mean(ious):.4f}")
    print(f"Median IoU:    {np.median(ious):.4f}")
    print(f"Std Dev:       {np.std(ious):.4f}")
    print(f"Min IoU:       {np.min(ious):.4f}")
    print(f"Max IoU:       {np.max(ious):.4f}")
    print()
    print(f"IoU >= 0.9:    {np.sum(ious >= 0.9):4d} ({100*np.sum(ious >= 0.9)/len(ious):5.1f}%)")
    print(f"IoU >= 0.8:    {np.sum(ious >= 0.8):4d} ({100*np.sum(ious >= 0.8)/len(ious):5.1f}%)")
    print(f"IoU >= 0.7:    {np.sum(ious >= 0.7):4d} ({100*np.sum(ious >= 0.7)/len(ious):5.1f}%)")
    print("="*60)

    # 找出最好和最差的樣本
    best_idx = np.argmax(ious)
    worst_idx = np.argmin(ious)

    print(f"\nVisualizing best and worst predictions...")

    os.makedirs('inference_results', exist_ok=True)

    # 最好的樣本
    result = predictor.predict_from_dataset(test_dataset, best_idx)
    predictor.visualize_prediction(
        result['start_mask'],
        result['end_mask'],
        result['prediction'],
        target=result['target'],
        motion=result['motion'],
        iou=result['iou'],
        save_path='inference_results/best_prediction.png'
    )
    print(f"Best prediction (IoU: {result['iou']:.4f}) saved")

    # 最差的樣本
    result = predictor.predict_from_dataset(test_dataset, worst_idx)
    predictor.visualize_prediction(
        result['start_mask'],
        result['end_mask'],
        result['prediction'],
        target=result['target'],
        motion=result['motion'],
        iou=result['iou'],
        save_path='inference_results/worst_prediction.png'
    )
    print(f"Worst prediction (IoU: {result['iou']:.4f}) saved")


if __name__ == '__main__':
    import sys

    print("="*60)
    print("Swept Area Neural Network - Inference Examples")
    print("="*60)

    if len(sys.argv) > 1:
        example = sys.argv[1]
    else:
        print("\n請選擇範例:")
        print("  1 - 從資料集預測")
        print("  2 - 自定義輸入預測")
        print("  3 - 批量預測並統計")
        print("  all - 執行所有範例")
        example = input("\n輸入選擇 (1/2/3/all): ").strip()

    if example == '1':
        example_1_predict_from_dataset()
    elif example == '2':
        example_2_predict_custom_input()
    elif example == '3':
        example_3_batch_prediction()
    elif example == 'all':
        example_1_predict_from_dataset()
        example_2_predict_custom_input()
        example_3_batch_prediction()
    else:
        print("無效的選擇")
