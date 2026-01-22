# Edition 7 - Dynamic Scaling + Early Motion Fusion

## 架構比較

| 特性 | Edition 1 | Edition 5 | Edition 7 |
|------|-----------|-----------|-----------|
| 動態縮放 | ❌ | ✅ | ✅ |
| Motion 融合位置 | 開頭 (concat) | Bottleneck (add) | 開頭 (concat) |
| Motion 處理方式 | broadcast → concat | FC → add | broadcast → concat |
| enc1 input channels | 5 (2+3) | 2 | 5 (2+3) |
| motion_fc 層 | ❌ | ✅ (3→64→128→256) | ❌ |

## 架構詳解

### Edition 1 的 Motion 融合（開頭）
```python
# Motion broadcast 到 spatial dimensions
motion_map = motion.view(b, 3, 1, 1).expand(b, 3, h, w)  # [B, 3, H, W]
# Concat with input masks
x = torch.cat([x, motion_map], dim=1)  # [B, 5, H, W]
# 進入 encoder
e1 = self.enc1(x)  # enc1: 5 → 32
```

### Edition 5 的 Motion 融合（Bottleneck）
```python
# Encoder 處理純 masks
e1 = self.enc1(x)  # enc1: 2 → 32
...
p4 = self.pool(e4)  # [B, 256, 8, 8]

# Motion 通過 FC 處理後在 bottleneck 融合
motion_emb = self.motion_fc(motion)  # [B, 256]
motion_emb = motion_emb.view(-1, 256, 1, 1).expand(-1, -1, 8, 8)
bottleneck_in = p4 + motion_emb  # add fusion
```

### Edition 7 的 Motion 融合（開頭，與 Ed1 相同）
```python
# 與 Edition 1 相同的開頭融合方式
motion_map = motion.view(b, 3, 1, 1).expand(b, 3, h, w)  # [B, 3, H, W]
x = torch.cat([x, motion_map], dim=1)  # [B, 5, H, W]
e1 = self.enc1(x)  # enc1: 5 → 32

# Bottleneck 不需要 motion（已在開頭融合）
b = self.bottleneck(p4)  # 不加 motion_emb
```

## 使用方式

### 訓練
```bash
cd edition7
python train_swept_area_net_ed7.py
```

### 數據集
使用與 Edition 5 相同格式的數據集（dataset_ed5）

## 預期差異

- **參數量**：Ed7 比 Ed5 少（沒有 motion_fc），但 enc1 稍大
- **計算速度**：Ed7 可能更快（沒有額外的 FC 計算）
- **精度**：需要實驗比較，理論上早期融合可能更好捕捉 motion-shape 交互
