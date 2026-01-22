"""
消融實驗 2: Dynamic Scaling 的影響
Ablation Study 2: Impact of Dynamic Scaling

比較對象:
- Ed7 (baseline): U-Net + Early Motion Fusion + Dynamic Scaling
- Ablation 2: U-Net + Early Motion Fusion + NO Dynamic Scaling (Fixed Coordinate)

實驗設計:
1. 生成無動態縮放的數據集（固定坐標系統）
2. 使用與 Ed7 相同的網絡架構訓練
3. 比較驗證 IoU

預期結論:
- 如果 Ed7 >> Ablation2: Dynamic scaling 提供了重要的尺度不變性
- 如果 Ed7 ≈ Ablation2: 網絡可以自行學習處理不同尺度
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import List, Tuple, Dict


# ==================== 數據生成器 ====================

@dataclass
class Config:
    """配置 (x, y, theta)"""
    x: float
    y: float
    theta: float


class Polygon:
    """多邊形類"""
    def __init__(self, x: float, y: float, theta: float, vertices: List[Tuple[float, float]]):
        self.x = x
        self.y = y
        self.theta = theta
        self.vertices = vertices

    def get_global_vertices(self) -> List[Tuple[float, float]]:
        cos_theta = np.cos(self.theta)
        sin_theta = np.sin(self.theta)

        global_vertices = []
        for vx, vy in self.vertices:
            global_x = self.x + vx * cos_theta - vy * sin_theta
            global_y = self.y + vx * sin_theta + vy * cos_theta
            global_vertices.append((global_x, global_y))

        return global_vertices

    def set_config(self, config: Config):
        self.x = config.x
        self.y = config.y
        self.theta = config.theta


class ShapeLibrary:
    """形狀庫（與 Ed5 相同）"""

    @staticmethod
    def get_L_shape(scale: float = 1.0) -> List[Tuple[float, float]]:
        base = [
            (-53.17, 81.17), (-70.17, -47.83), (94.83, -63.83),
            (90.83, -30.83), (-29.17, -12.83), (-33.17, -74.17)
        ]
        return [(x * scale, y * scale) for x, y in base]

    @staticmethod
    def get_T_shape(scale: float = 1.0) -> List[Tuple[float, float]]:
        base = [
            (-60, 40), (-60, 20), (-20, 20), (-20, -60),
            (20, -60), (20, 20), (60, 20), (60, 40)
        ]
        return [(x * scale, y * scale) for x, y in base]

    @staticmethod
    def get_U_shape(scale: float = 1.0) -> List[Tuple[float, float]]:
        base = [
            (-50, 60), (-50, -60), (-30, -60), (-30, 40),
            (30, 40), (30, -60), (50, -60), (50, 60)
        ]
        return [(x * scale, y * scale) for x, y in base]

    @staticmethod
    def get_rectangle(scale: float = 1.0, aspect: float = 2.0) -> List[Tuple[float, float]]:
        w = 50 * scale
        h = w / aspect
        return [(-w, -h), (-w, h), (w, h), (w, -h)]

    @staticmethod
    def get_triangle(scale: float = 1.0) -> List[Tuple[float, float]]:
        base = [(0, 60), (-52, -30), (52, -30)]
        return [(x * scale, y * scale) for x, y in base]


class FixedCoordinateGenerator:
    """
    消融實驗 2: 固定坐標系統數據生成器

    與 Ed5/Ed7 的區別：
    - 不使用動態縮放
    - 使用固定的工作空間坐標系統 (0-700mm)
    - 物體可能很小或很大（不標準化到 60%）
    """

    def __init__(self,
                 image_size: int = 128,
                 workspace_min: float = 0.0,
                 workspace_max: float = 700.0):
        self.image_size = image_size
        self.workspace_min = workspace_min
        self.workspace_max = workspace_max
        self.workspace_range = workspace_max - workspace_min
        self.shape_lib = ShapeLibrary()

    def world_to_pixel(self, x: float, y: float) -> Tuple[int, int]:
        """固定坐標變換（無動態縮放）"""
        px = int((x - self.workspace_min) / self.workspace_range * (self.image_size - 1))
        py = int((y - self.workspace_min) / self.workspace_range * (self.image_size - 1))
        px = np.clip(px, 0, self.image_size - 1)
        py = np.clip(py, 0, self.image_size - 1)
        return px, py

    def polygon_to_mask(self, vertices: List[Tuple[float, float]]) -> np.ndarray:
        """將多邊形轉換為 mask（固定坐標系統）"""
        mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)

        pixel_vertices = [self.world_to_pixel(x, y) for x, y in vertices]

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

    def sample_shape(self, difficulty: str = 'medium') -> Tuple[List[Tuple[float, float]], str, float]:
        """採樣形狀（與 Ed5 相同但尺度範圍受限於工作空間）"""
        if difficulty == 'easy':
            shapes = ['L', 'rectangle', 'triangle']
            scale_range = (0.8, 1.2)
        elif difficulty == 'medium':
            shapes = ['L', 'T', 'U', 'rectangle', 'triangle']
            scale_range = (0.5, 1.5)
        else:  # hard
            shapes = ['L', 'T', 'U', 'rectangle', 'triangle']
            scale_range = (0.3, 2.0)  # 受限於工作空間

        shape_name = np.random.choice(shapes)
        scale = np.random.uniform(*scale_range)

        if shape_name == 'L':
            vertices = self.shape_lib.get_L_shape(scale)
        elif shape_name == 'T':
            vertices = self.shape_lib.get_T_shape(scale)
        elif shape_name == 'U':
            vertices = self.shape_lib.get_U_shape(scale)
        elif shape_name == 'rectangle':
            aspect = np.random.uniform(1.5, 3.5)
            vertices = self.shape_lib.get_rectangle(scale, aspect)
        else:  # triangle
            vertices = self.shape_lib.get_triangle(scale)

        return vertices, shape_name, scale

    def sample_motion(self) -> Tuple[Config, Config, float]:
        """
        採樣運動（受限於工作空間）
        """
        # 計算形狀大小以確保在工作空間內
        margin = 100

        x0 = np.random.uniform(margin, self.workspace_max - margin)
        y0 = np.random.uniform(margin, self.workspace_max - margin)
        theta0 = np.random.uniform(0, 2 * np.pi)
        start_config = Config(x0, y0, theta0)

        # 運動距離（受限於工作空間）
        max_distance = min(300, (self.workspace_max - 2 * margin) / 2)
        distance = np.random.choice([
            np.random.uniform(10, 50),
            np.random.uniform(50, 150),
            np.random.uniform(150, max_distance),
        ], p=[0.3, 0.5, 0.2])

        # 隨機方向
        direction = np.random.uniform(0, 2 * np.pi)
        dx = distance * np.cos(direction)
        dy = distance * np.sin(direction)

        x1 = np.clip(x0 + dx, margin, self.workspace_max - margin)
        y1 = np.clip(y0 + dy, margin, self.workspace_max - margin)
        theta1 = theta0 + np.random.uniform(-np.pi/2, np.pi/2)

        end_config = Config(x1, y1, theta1)

        actual_distance = np.sqrt((x1 - x0)**2 + (y1 - y0)**2)

        return start_config, end_config, actual_distance

    def generate_swept_area_mask(self, polygon: Polygon,
                                 start_config: Config,
                                 end_config: Config,
                                 interpolation_steps: int = 100) -> np.ndarray:
        """生成 swept area mask（固定坐標系統）"""
        mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)

        for i in range(interpolation_steps + 1):
            t = i / interpolation_steps
            config = Config(
                x=start_config.x + t * (end_config.x - start_config.x),
                y=start_config.y + t * (end_config.y - start_config.y),
                theta=start_config.theta + t * (end_config.theta - start_config.theta)
            )

            polygon.set_config(config)
            vertices = polygon.get_global_vertices()
            polygon_mask = self.polygon_to_mask(vertices)
            mask = np.maximum(mask, polygon_mask)

        return mask

    def create_sample(self, difficulty: str = 'medium') -> Dict:
        """創建樣本（固定坐標系統，無動態縮放）"""
        shape_vertices, shape_name, shape_scale = self.sample_shape(difficulty)
        start_config, end_config, distance = self.sample_motion()

        polygon = Polygon(0, 0, 0, shape_vertices)

        # 獲取全局頂點
        polygon.set_config(start_config)
        start_vertices = polygon.get_global_vertices()
        start_mask = self.polygon_to_mask(start_vertices)

        polygon.set_config(end_config)
        end_vertices = polygon.get_global_vertices()
        end_mask = self.polygon_to_mask(end_vertices)

        # Swept area
        interpolation_steps = max(50, min(150, int(distance / 3)))
        swept_mask = self.generate_swept_area_mask(
            polygon, start_config, end_config, interpolation_steps
        )

        # 計算運動特徵（歸一化到工作空間）
        delta_x = end_config.x - start_config.x
        delta_y = end_config.y - start_config.y
        delta_theta = end_config.theta - start_config.theta
        delta_theta = np.arctan2(np.sin(delta_theta), np.cos(delta_theta))

        # 歸一化到 [-1, 1]（相對於工作空間）
        delta_x_normalized = delta_x / self.workspace_range
        delta_y_normalized = delta_y / self.workspace_range
        delta_theta_normalized = delta_theta / np.pi

        delta_pose = np.array([delta_x_normalized, delta_y_normalized, delta_theta_normalized])

        return {
            'start_mask': start_mask,
            'end_mask': end_mask,
            'swept_mask': swept_mask,
            'delta_pose': delta_pose,
            'distance': distance
        }

    def generate_dataset(self,
                        n_samples: int = 20000,
                        difficulty_distribution: Dict[str, float] = None,
                        save_dir: str = 'dataset_ablation2_no_scaling'):
        """生成數據集"""

        if difficulty_distribution is None:
            difficulty_distribution = {'easy': 0.2, 'medium': 0.5, 'hard': 0.3}

        os.makedirs(save_dir, exist_ok=True)

        print(f"\n{'='*60}")
        print(f"Ablation 2 - No Dynamic Scaling Dataset Generation")
        print(f"{'='*60}")
        print(f"Target samples: {n_samples}")
        print(f"Workspace: [{self.workspace_min}, {self.workspace_max}]")
        print(f"Image size: {self.image_size}x{self.image_size}")
        print(f"Dynamic Scaling: DISABLED (fixed coordinate)")
        print(f"{'='*60}\n")

        for i in tqdm(range(n_samples), desc="Generating"):
            difficulty = np.random.choice(
                list(difficulty_distribution.keys()),
                p=list(difficulty_distribution.values())
            )

            sample = self.create_sample(difficulty)

            save_path = os.path.join(save_dir, f'sample_{i:06d}.npz')
            np.savez_compressed(
                save_path,
                start_mask=sample['start_mask'],
                end_mask=sample['end_mask'],
                swept_mask=sample['swept_mask'],
                delta_pose=sample['delta_pose'],
                distance=sample['distance']
            )

        print(f"\nDataset saved to: {save_dir}")
        print(f"Total samples: {n_samples}")


# ==================== 數據集和模型 ====================

class SweptAreaDatasetNoScaling(Dataset):
    """無動態縮放的數據集"""

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.samples = [f for f in os.listdir(data_dir) if f.startswith('sample_') and f.endswith('.npz')]
        self.samples.sort()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample_path = os.path.join(self.data_dir, self.samples[idx])
        data = np.load(sample_path)

        start_mask = data['start_mask']
        end_mask = data['end_mask']
        swept_mask = data['swept_mask']
        delta_pose = data['delta_pose']

        input_tensor = torch.stack([
            torch.FloatTensor(start_mask),
            torch.FloatTensor(end_mask)
        ])

        motion_tensor = torch.FloatTensor(delta_pose)
        target_tensor = torch.FloatTensor(swept_mask).unsqueeze(0)

        return {
            'input': input_tensor,
            'motion': motion_tensor,
            'target': target_tensor
        }


class SimpleUNetEd7Style(nn.Module):
    """
    與 Ed7 相同的架構（Early Motion Fusion）
    但用於無動態縮放的數據
    """

    def __init__(self, in_channels=2):
        super().__init__()

        # 注意：輸入通道 = in_channels + 3 (motion)
        self.enc1 = self._make_encoder_block(in_channels + 3, 32)
        self.enc2 = self._make_encoder_block(32, 64)
        self.enc3 = self._make_encoder_block(64, 128)
        self.enc4 = self._make_encoder_block(128, 256)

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
        """
        Args:
            x: [B, 2, H, W] - start and end masks
            motion: [B, 3] - normalized delta pose

        Returns:
            output: [B, 1, H, W] - predicted swept area
        """
        b, _, h, w = x.shape

        # Early Motion Fusion（與 Ed7 相同）
        motion_map = motion.view(b, 3, 1, 1).expand(b, 3, h, w)
        x = torch.cat([x, motion_map], dim=1)

        # Encoder
        e1 = self.enc1(x)
        p1 = self.pool(e1)

        e2 = self.enc2(p1)
        p2 = self.pool(e2)

        e3 = self.enc3(p2)
        p3 = self.pool(e3)

        e4 = self.enc4(p3)
        p4 = self.pool(e4)

        # Bottleneck
        b = self.bottleneck(p4)

        # Decoder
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


def calculate_iou(pred, target, threshold=0.5):
    """計算 IoU"""
    pred_binary = (pred > threshold).float()
    target_binary = target

    intersection = (pred_binary * target_binary).sum()
    union = pred_binary.sum() + target_binary.sum() - intersection

    iou = (intersection + 1e-6) / (union + 1e-6)
    return iou.item()


def train_epoch(model, dataloader, criterion, optimizer, device):
    """訓練一個 epoch"""
    model.train()
    total_loss = 0
    total_iou = 0

    for batch in tqdm(dataloader, desc="Training", leave=False):
        inputs = batch['input'].to(device)
        motion = batch['motion'].to(device)
        targets = batch['target'].to(device)

        optimizer.zero_grad()

        outputs = model(inputs, motion)
        loss = criterion(outputs, targets)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_iou += calculate_iou(outputs, targets)

    avg_loss = total_loss / len(dataloader)
    avg_iou = total_iou / len(dataloader)

    return avg_loss, avg_iou


def validate(model, dataloader, criterion, device):
    """驗證"""
    model.eval()
    total_loss = 0
    total_iou = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating", leave=False):
            inputs = batch['input'].to(device)
            motion = batch['motion'].to(device)
            targets = batch['target'].to(device)

            outputs = model(inputs, motion)
            loss = criterion(outputs, targets)

            total_loss += loss.item()
            total_iou += calculate_iou(outputs, targets)

    avg_loss = total_loss / len(dataloader)
    avg_iou = total_iou / len(dataloader)

    return avg_loss, avg_iou


def main():
    """主程序"""
    import argparse

    parser = argparse.ArgumentParser(description='Ablation 2: No Dynamic Scaling')
    parser.add_argument('--generate', action='store_true', help='Generate dataset')
    parser.add_argument('--train', action='store_true', help='Train model')
    parser.add_argument('--n_samples', type=int, default=20000, help='Number of samples to generate')
    args = parser.parse_args()

    if not args.generate and not args.train:
        args.generate = True
        args.train = True

    script_dir = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(script_dir, 'dataset_ablation2_no_scaling')

    # Step 1: 生成數據集
    if args.generate:
        print("\n" + "="*60)
        print("消融實驗 2: Dynamic Scaling 的影響")
        print("Step 1: 生成無動態縮放的數據集")
        print("="*60)

        generator = FixedCoordinateGenerator(
            image_size=128,
            workspace_min=0.0,
            workspace_max=700.0
        )

        generator.generate_dataset(
            n_samples=args.n_samples,
            difficulty_distribution={'easy': 0.2, 'medium': 0.5, 'hard': 0.3},
            save_dir=DATA_DIR
        )

    # Step 2: 訓練
    if args.train:
        print("\n" + "="*60)
        print("消融實驗 2: Dynamic Scaling 的影響")
        print("Step 2: 訓練模型（無動態縮放數據）")
        print("="*60)

        if not os.path.exists(DATA_DIR):
            print(f"Error: Dataset not found at {DATA_DIR}")
            print("Please run with --generate first")
            return

        BATCH_SIZE = 32
        EPOCHS = 100
        LEARNING_RATE = 1e-3
        DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        print(f"\nDevice: {DEVICE}")
        print(f"Data directory: {DATA_DIR}")
        print(f"Batch size: {BATCH_SIZE}")
        print(f"Learning rate: {LEARNING_RATE}")
        print(f"Epochs: {EPOCHS}")
        print(f"Dynamic Scaling: DISABLED")
        print()

        # 數據集
        dataset = SweptAreaDatasetNoScaling(DATA_DIR)
        print(f"Total samples: {len(dataset)}")

        train_size = int(0.9 * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size]
        )

        print(f"Train samples: {train_size}")
        print(f"Val samples: {val_size}\n")

        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

        # 模型
        model = SimpleUNetEd7Style(in_channels=2).to(DEVICE)

        total_params = sum(p.numel() for p in model.parameters())
        print(f"Total parameters: {total_params:,}\n")

        criterion = nn.BCELoss()
        optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=5
        )

        best_val_iou = 0
        history = {'train_loss': [], 'train_iou': [], 'val_loss': [], 'val_iou': []}

        os.makedirs(os.path.join(script_dir, 'models_ablation2_no_scaling'), exist_ok=True)

        print("="*60)
        print("Starting training...")
        print("="*60 + "\n")

        for epoch in range(EPOCHS):
            print(f"Epoch {epoch+1}/{EPOCHS}")

            train_loss, train_iou = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
            val_loss, val_iou = validate(model, val_loader, criterion, DEVICE)

            history['train_loss'].append(train_loss)
            history['train_iou'].append(train_iou)
            history['val_loss'].append(val_loss)
            history['val_iou'].append(val_iou)

            scheduler.step(val_iou)

            print(f"  Train Loss: {train_loss:.4f}, Train IoU: {train_iou:.4f}")
            print(f"  Val Loss: {val_loss:.4f}, Val IoU: {val_iou:.4f}")

            if val_iou > best_val_iou:
                best_val_iou = val_iou
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_iou': val_iou,
                    'ablation': 'Ablation 2 - No Dynamic Scaling'
                }, os.path.join(script_dir, 'best_model_ablation2_no_scaling.pth'))
                print(f"  * New best model! (IoU: {val_iou:.4f})")

            print()

        print("\n" + "="*60)
        print("Training Complete!")
        print("="*60)
        print(f"Best validation IoU: {best_val_iou:.4f}")
        print("="*60 + "\n")


if __name__ == '__main__':
    main()
