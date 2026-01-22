# Edition 6 - 纯视觉输入（无Motion）

## 概述

Edition 6 是一个实验版本，旨在测试**只使用 start mask 和 end mask**作为输入，**不使用 motion 信息**的效果。

### 与 Edition 5 的对比

| 特性 | Edition 5 | Edition 6 |
|-----|-----------|-----------|
| 输入 | start mask + end mask + motion | start mask + end mask |
| Motion信息 | 使用 (dx, dy, dθ) | 不使用 |
| 网络架构 | U-Net + Motion Embedding | 纯 U-Net |
| 目的 | 融合视觉和运动信息 | 测试纯视觉能否推断运动 |

## 核心问题

**网络能否仅从 start 和 end masks 推断出中间的运动轨迹？**

- 如果 Edition 6 的性能与 Edition 5 相近 → motion 信息可能是冗余的
- 如果 Edition 6 的性能明显下降 → motion 信息是必要的

## 文件说明

### 1. `train_swept_area_net_ed6.py`
训练脚本，主要修改：
- `SimpleUNetNoMotion` 类：移除了 motion embedding 和相关层
- `SweptAreaDataset`：不返回 motion 信息
- `train_epoch` 和 `validate`：不传递 motion 参数

### 2. `d_ed6.py`
交互式测试工具，主要修改：
- 导入 `SimpleUNetNoMotion` 而不是 `SimpleUNet`
- `ModelTester.predict()`：不计算和传递 motion 参数
- 界面显示强调"Pure Vision"

### 3. `ghd_ed6.py`
数据生成器（与 Edition 5 相同）：
- 数据格式完全相同
- 包含 start_mask, end_mask, swept_mask, delta_pose
- **可以直接使用 Edition 5 的数据集**

## 使用方法

### 训练

可以使用 Edition 5 的数据集（推荐）：
```bash
cd edition6
python train_swept_area_net_ed6.py
```

或者生成新的数据集：
```bash
python ghd_ed6.py  # 生成到 dataset_ed6/
```

### 测试

训练完成后，使用交互式测试工具：
```bash
python d_ed6.py
```

## 预期结果

### 可能的情况

#### 情况 1：性能相近 (IoU 差距 < 5%)
**结论**：网络能够从视觉信息推断运动，motion 输入可能是冗余的
- 优点：输入更简单，不需要运动传感器
- 适用场景：只有视觉输入的场景

#### 情况 2：性能下降 5-15%
**结论**：motion 信息有帮助，但不是必需的
- 可以考虑使用 edition 6 作为 fallback（当 motion 不可用时）

#### 情况 3：性能显著下降 (> 15%)
**结论**：motion 信息对准确预测 swept area 至关重要
- 应该继续使用 Edition 5
- 说明轨迹预测需要明确的运动信息

## 对比实验

### 建议的实验步骤

1. **使用相同数据集训练两个版本**
   ```bash
   # Edition 5
   cd edition5
   python train_swept_area_net_ed5.py

   # Edition 6
   cd edition6
   python train_swept_area_net_ed6.py
   ```

2. **记录关键指标**
   - Training IoU
   - Validation IoU
   - Inference time
   - 不同运动类型的表现（平移、旋转、组合）

3. **可视化对比**
   - 比较两个版本在相同测试用例上的预测
   - 分析 Edition 6 失败的案例
   - 找出哪些运动类型最依赖 motion 信息

## 关键发现点

关注以下几个问题：

1. **简单运动 vs 复杂运动**
   - Edition 6 在纯平移时表现如何？
   - 纯旋转呢？
   - 平移+旋转组合呢？

2. **大运动 vs 小运动**
   - 大幅度运动时，Edition 6 能否正确预测？
   - 小幅度运动时的表现？

3. **运动方向**
   - 是否某些方向的运动更难预测？

## 理论分析

### Edition 6 的优势
- 更简单的网络架构
- 更少的参数
- 不需要运动传感器数据
- 可能更容易部署

### Edition 6 的劣势
- 缺少明确的运动信息
- 可能对复杂运动轨迹的预测不准确
- 可能无法区分多种可能的路径

### 核心挑战
从 start 和 end 两个配置，理论上存在**无穷多条**可能的路径。网络需要学习：
- 哪些路径是"合理的"（基于训练数据分布）
- 如何在没有运动信息的情况下推断最可能的路径

## 后续工作

根据实验结果，可能的后续方向：

1. **如果 Edition 6 表现良好**
   - 分析网络学到了什么（attention maps, feature visualization）
   - 研究是否可以进一步简化

2. **如果 Edition 6 表现不佳**
   - 分析失败案例
   - 考虑轻量级的 motion encoding（而不是完全去除）
   - 研究 motion 信息的最小必要形式

3. **混合方法**
   - Motion as optional input（有则用，无则不用）
   - Multi-task learning（同时预测 swept area 和 motion）

## 总结

Edition 6 是一个重要的消融实验（ablation study），用于评估 motion 输入的价值。通过与 Edition 5 的对比，我们可以：
- 理解不同输入模态的贡献
- 为实际应用选择最合适的架构
- 指导未来的改进方向
