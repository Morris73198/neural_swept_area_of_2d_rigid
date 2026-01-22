"""
Edition 7 推理腳本

用於在 RRT 或其他應用中使用 Edition 7 模型
"""

import torch
import torch.nn as nn
import numpy as np
import cv2
from typing import List, Tuple
import math


class SimpleUNetEd7(nn.Module):
    """Edition 7: U-Net with Motion Fusion at Beginning"""

    def __init__(self, in_channels=2):
        super().__init__()

        # 第一個 encoder 的 input channels = in_channels + 3 (motion)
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
        b, _, h, w = x.shape

        # Motion fusion at beginning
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

        return torch.sigmoid(self.out_conv(d1))


class DynamicScalingHelper:
    """動態縮放輔助類"""

    def __init__(self, image_size: int = 128, target_object_ratio: float = 0.6):
        self.image_size = image_size
        self.target_object_ratio = target_object_ratio
        self.target_size_pixels = int(image_size * target_object_ratio)

    def world_to_pixel(self, x: float, y: float,
                       center_x: float, center_y: float,
                       scale_factor: float) -> Tuple[int, int]:
        dx = x - center_x
        dy = y - center_y
        dx_scaled = dx * scale_factor
        dy_scaled = dy * scale_factor
        px = int(self.image_size / 2 + dx_scaled)
        py = int(self.image_size / 2 - dy_scaled)
        px = np.clip(px, 0, self.image_size - 1)
        py = np.clip(py, 0, self.image_size - 1)
        return px, py

    def polygon_to_mask(self, vertices: List[Tuple[float, float]],
                        center_x: float, center_y: float,
                        scale_factor: float) -> np.ndarray:
        mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        if len(vertices) < 3:
            return mask
        pixel_vertices = np.array([
            self.world_to_pixel(x, y, center_x, center_y, scale_factor)
            for x, y in vertices
        ], dtype=np.int32)
        cv2.fillPoly(mask, [pixel_vertices], 1)
        return mask


class CollisionDetectorEd7:
    """Edition 7 碰撞檢測器"""

    def __init__(self, model_path: str, device: str = 'cuda', image_size: int = 128, use_fp16: bool = True):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.image_size = image_size
        self.use_fp16 = use_fp16 and torch.cuda.is_available()
        self.scaling_helper = DynamicScalingHelper(image_size=image_size)

        print(f"Loading Edition 7 model: {model_path}")
        self.model = SimpleUNetEd7(in_channels=2).to(self.device)

        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        if self.use_fp16:
            self.model = self.model.half()
            print("FP16 mode enabled")

        try:
            dummy_input = torch.zeros(1, 2, image_size, image_size, device=self.device)
            dummy_motion = torch.zeros(1, 3, device=self.device)
            if self.use_fp16:
                dummy_input = dummy_input.half()
                dummy_motion = dummy_motion.half()
            self.model = torch.jit.trace(self.model, (dummy_input, dummy_motion))
            print("JIT compilation enabled")
        except Exception as e:
            print(f"JIT compilation failed: {e}")

        val_iou = checkpoint.get('val_iou', 0)
        print(f"Model loaded (Val IoU: {val_iou:.4f}, Device: {self.device})")

        self.nn_prediction_count = 0

    def reset_counters(self):
        self.nn_prediction_count = 0

    def predict_swept_area(self, robot_vertices, start_config, end_config):
        """預測 swept area"""
        self.nn_prediction_count += 1

        # 計算 bounding box
        cos_s, sin_s = math.cos(start_config.theta), math.sin(start_config.theta)
        cos_e, sin_e = math.cos(end_config.theta), math.sin(end_config.theta)

        start_verts = [(start_config.x + vx*cos_s - vy*sin_s,
                        start_config.y + vx*sin_s + vy*cos_s)
                       for vx, vy in robot_vertices]
        end_verts = [(end_config.x + vx*cos_e - vy*sin_e,
                      end_config.y + vx*sin_e + vy*cos_e)
                     for vx, vy in robot_vertices]

        all_xs = [v[0] for v in start_verts + end_verts]
        all_ys = [v[1] for v in start_verts + end_verts]

        min_x, max_x = min(all_xs), max(all_xs)
        min_y, max_y = min(all_ys), max(all_ys)

        center_x = (min_x + max_x) / 2
        center_y = (min_y + max_y) / 2
        world_size = max(max_x - min_x, max_y - min_y)
        scale_factor = (self.image_size * 0.6) / (world_size + 1e-6)

        start_mask = self.scaling_helper.polygon_to_mask(start_verts, center_x, center_y, scale_factor)
        end_mask = self.scaling_helper.polygon_to_mask(end_verts, center_x, center_y, scale_factor)

        # Motion
        dx = (end_config.x - start_config.x) / (world_size + 1e-6)
        dy = (end_config.y - start_config.y) / (world_size + 1e-6)
        dtheta = end_config.theta - start_config.theta
        if dtheta > math.pi:
            dtheta -= 2 * math.pi
        elif dtheta < -math.pi:
            dtheta += 2 * math.pi
        dtheta = dtheta / math.pi

        # Prepare tensors
        dtype = torch.float16 if self.use_fp16 else torch.float32
        input_tensor = torch.zeros(1, 2, self.image_size, self.image_size, dtype=dtype, device=self.device)
        input_tensor[0, 0] = torch.from_numpy(start_mask.astype(np.float32))
        input_tensor[0, 1] = torch.from_numpy(end_mask.astype(np.float32))

        motion_tensor = torch.tensor([[dx, dy, dtheta]], dtype=dtype, device=self.device)

        with torch.no_grad():
            output = self.model(input_tensor, motion_tensor)
            swept_area = (output.squeeze().cpu().numpy() > 0.5).astype(np.uint8)

        scaling_info = {
            'center_x': center_x, 'center_y': center_y,
            'scale_factor': scale_factor, 'world_size': world_size
        }

        return swept_area, scaling_info


# 簡單的 Config 類（用於測試）
class Config:
    def __init__(self, x, y, theta):
        self.x = x
        self.y = y
        self.theta = theta


if __name__ == "__main__":
    import os

    print("Edition 7 Inference Test")
    print("=" * 50)

    model_path = "best_model_ed7.pth"
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        print("Please train the model first using train_swept_area_net_ed7.py")
        exit(1)

    detector = CollisionDetectorEd7(model_path)

    # 測試
    robot_vertices = [(70, 0), (-20, 15), (-20, -15)]  # triangle
    start = Config(100, 100, 0)
    end = Config(150, 120, 0.5)

    swept, info = detector.predict_swept_area(robot_vertices, start, end)
    print(f"\nTest prediction:")
    print(f"  Swept area shape: {swept.shape}")
    print(f"  Non-zero pixels: {np.sum(swept)}")
    print(f"  Scaling info: center=({info['center_x']:.1f}, {info['center_y']:.1f}), scale={info['scale_factor']:.3f}")
