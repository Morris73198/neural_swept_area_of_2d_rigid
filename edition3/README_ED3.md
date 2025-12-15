# Edition 3 - Bounding Box Normalization

## 核心概念

Edition 3 使用**實際運動包絡（Bounding Box）正規化**方法，與 Edition 2 的固定 workspace 正規化不同。

### 正規化方法

```python
# 計算起點和終點物體的邊界框
start_bbox = [start_min_x, start_min_y, start_max_x, start_max_y]
end_bbox = [end_min_x, end_min_y, end_max_x, end_max_y]

# 計算正規化尺度（包含物體大小的運動包絡）
norm_x = abs(start_min_x - end_max_x)
norm_y = abs(start_min_y - end_max_y)

# 正規化 delta
delta_x_normalized = (end_x - start_x) / norm_x
delta_y_normalized = (end_y - start_y) / norm_y
delta_theta_normalized = (end_theta - start_theta) / (2 * pi)
```

## 優點 ✅

1. **自適應物體大小**: 自動適應不同大小的物體
2. **自適應 workspace**: 不依賴固定的 workspace 大小
3. **尺度不變性**: 相同的相對運動會得到相同的正規化值

## 取捨 ⚠️

1. **絕對尺度信息丟失**: 模型無法區分「小物體移動 10mm」和「大物體移動 1000mm」（如果相對比例相同）
2. **運動幅度混淆**: 不同絕對尺度的運動正規化後可能看起來一樣
3. **訓練不一致**: 不同樣本的正規化尺度差異巨大，可能增加訓練難度

## 文件說明

### 1. ghd_ed3.py
**數據集生成器**

```bash
python ghd_ed3.py
```

功能：
- 生成使用 Bounding Box 正規化的訓練數據
- 每個樣本包含：
  - `delta_pose`: 預計算的正規化 delta
  - `normalization_scale`: 正規化尺度 [norm_x, norm_y]
  - `start_bbox` / `end_bbox`: 物體邊界框信息

輸出：
- `dataset_ed3/samples/`: 訓練樣本
- `dataset_ed3/config.json`: 數據集配置
- `dataset_ed3/stats.json`: 統計信息（包含正規化尺度統計）

### 2. train_swept_area_net_ed3.py
**訓練腳本**

```bash
python train_swept_area_net_ed3.py
```

功能：
- 訓練使用 Bounding Box 正規化數據的模型
- 直接使用預計算的 `delta_pose`
- 保存最佳模型為 `best_model_ed3.pth`

輸出：
- `best_model_ed3.pth`: 最佳模型
- `training_visualizations_ed3/`: 訓練過程可視化
- `final_training_curves_ed3.png`: 最終訓練曲線

### 3. t_ed3.py
**泛化能力測試**

```bash
python t_ed3.py
```

功能：
- 測試模型對新形狀和新運動的泛化能力
- **自動計算 Bounding Box 正規化**（測試時需要）
- 對比 Ground Truth vs Neural Network

輸出：
- `generalization_test_results_ed3/`: 測試結果圖片
- 終端輸出：詳細指標統計

### 4. d_ed3.py
**互動式測試工具**

```bash
python d_ed3.py
```

功能：
- 繪製自定義形狀
- 設置起點和終點姿態
- 實時對比 GT vs NN 預測
- **自動使用 Bounding Box 正規化**

操作：
1. 左鍵點擊：添加頂點 / 設置位置
2. 右鍵點擊：完成形狀繪製
3. 拖拽滑鼠：設置角度
4. [S]：設置起點姿態
5. [E]：設置終點姿態
6. [T]：執行測試（GT + NN 對比）
7. [R]：重置所有狀態

## 使用流程

### 步驟 1: 生成數據集
```bash
cd /home/morris/swept/edition3
python ghd_ed3.py
```

等待數據生成完成（約 20,000 樣本）。

### 步驟 2: 訓練模型
```bash
python train_swept_area_net_ed3.py
```

訓練完成後會得到 `best_model_ed3.pth`。

### 步驟 3: 測試泛化能力
```bash
python t_ed3.py
```

查看模型在各種形狀和運動上的表現。

### 步驟 4: 互動式測試（可選）
```bash
python d_ed3.py
```

自己繪製形狀並實時查看預測結果。

## 與 Edition 2 的差異

| 特性 | Edition 2 | Edition 3 |
|------|-----------|-----------|
| **正規化方法** | 固定 workspace_max | 實際運動包絡（Bounding Box） |
| **正規化公式** | `delta_x / workspace_max` | `delta_x / abs(start_min_x - end_max_x)` |
| **尺度感知** | 保留絕對尺度信息 | 丟失絕對尺度信息 |
| **適應性** | 依賴固定 workspace | 自適應物體大小和 workspace |
| **訓練一致性** | 所有樣本使用相同尺度 | 每個樣本使用不同尺度 |
| **物體大小泛化** | 較弱 | 理論上更強 |

## 預期效果

### 優勢場景
- 物體大小變化很大的情況
- workspace 大小不固定的應用
- 需要尺度不變性的任務

### 劣勢場景
- 需要區分絕對運動距離的任務
- 小物體精細運動 vs 大物體粗糙運動
- 需要一致的訓練尺度的情況

## 實驗建議

1. **對比實驗**: 在相同數據上對比 Edition 2 和 Edition 3 的表現
2. **尺度測試**: 測試模型對不同尺度物體的泛化能力
3. **混合方法**: 考慮是否可以將兩種正規化方法結合

## 注意事項

⚠️ **重要**: 測試時（t_ed3.py 和 d_ed3.py）會自動計算 Bounding Box 正規化，確保與訓練時一致。

⚠️ **數據兼容性**: Edition 3 的數據格式與 Edition 2 不兼容，因為包含了額外的字段：
- `delta_pose`: 預計算的正規化 delta
- `normalization_scale`: 正規化尺度
- `start_bbox` / `end_bbox`: 邊界框信息

## 調試信息

生成數據時會輸出正規化尺度統計：
```
⭐ 正規化尺度統計:
  Norm X: XXX.X ± XX.X
         範圍 [XX.X, XXX.X]
  Norm Y: XXX.X ± XX.X
         範圍 [XX.X, XXX.X]
```

這些統計信息可以幫助你了解數據的正規化分布。

## 下一步

如果 Edition 3 的結果不理想，可以考慮：
1. 返回 Edition 2 的固定正規化方法
2. 嘗試混合正規化：`delta_normalized = [delta_x/norm_x, delta_y/norm_y, delta_x/workspace_max, delta_y/workspace_max, delta_theta]`
3. 在網絡中添加尺度信息作為額外輸入

---

**Edition 3 - 探索尺度不變性的可能** 🚀
