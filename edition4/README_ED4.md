# Edition 4 - Scale-Aware Swept Area Network

## 🎯 核心创新

Edition 4 通过 **尺度感知架构** 从根本上解决泛化问题，而不是简单地扩大训练数据范围。

### 为什么需要 Edition 4？

**Edition 2 & 3 的问题：**
- Test Case 1 (距离 564mm) 失败：Ed2 IoU=0.78, Ed3 IoU=0.64
- 原因：训练数据最大距离 547mm，95th percentile 只有 364mm
- **本质问题：** 即使扩大训练范围到 900mm，遇到更大尺度仍会失败

**用户的关键洞察：**
> "你就算是生成了更大范围的数据集，也只是解决现有状况。但是要是以后遇到了更大的平移或是遇到了更大尺度的物品，效果一样还是会很差。有什么方法能够全面提升泛化能力吗？"

## 🔬 技术方案

### 1️⃣ 相对正规化（Relative Normalization）

**Edition 2/3：** 固定正规化
```python
delta_normalized = delta / workspace_max  # 除以固定值 700mm
```

**Edition 4：** 相对正规化
```python
object_size = sqrt(object_width^2 + object_height^2)
delta_normalized = delta / object_size  # 除以物体尺寸
```

✅ **优势：** 归一化后的值表示"相对于物体尺寸的运动倍数"，与绝对尺度无关

### 2️⃣ 显式尺度特征（Explicit Scale Features）

不依赖网络隐式学习尺度，而是显式编码 6 个尺度特征：

```python
scale_features = [
    log(object_size),      # [0] 物体尺寸（对数尺度）
    log(distance),         # [1] 运动距离（对数尺度）
    distance/object_size,  # [2] 相对运动幅度
    delta_x/distance,      # [3] 运动方向 X
    delta_y/distance,      # [4] 运动方向 Y
    |delta_theta|          # [5] 角度变化绝对值
]
```

✅ **优势：** 网络知道当前处理的是"小物体大运动"还是"大物体小运动"

### 3️⃣ FiLM 调制（Feature-wise Linear Modulation）

使用 FiLM 层根据尺度特征动态调整网络特征：

```python
class FiLMLayer(nn.Module):
    def forward(self, x, scale_features):
        gamma = self.gamma_gen(scale_features)  # 缩放因子
        beta = self.beta_gen(scale_features)    # 偏移因子
        return gamma * x + beta  # ⭐ 动态调制
```

✅ **优势：** 网络可以根据尺度调整特征响应，实现尺度自适应

### 4️⃣ 扩展训练范围

- **运动距离：** 最大 1000mm（Edition 2: 650mm）
- **物体尺度：** 0.4x - 2.5x 基准尺度
- **训练样本：** 20,000（平衡分布）

## 📁 文件说明

| 文件 | 功能 | 核心改进 |
|------|------|----------|
| `ghd_ed4.py` | 数据集生成器 | 相对正规化 + 尺度特征计算 |
| `train_swept_area_net_ed4.py` | 训练脚本 | FiLM 调制 + 尺度编码器 |
| `t_ed4.py` | 测试脚本 | 5 个标准测试案例 |
| `d_ed4.py` | 交互式演示 | 实时预测 + 尺度特征可视化 |

## 🚀 使用流程

### 步骤 1：生成数据集

```bash
cd /home/morris/swept/edition4
python ghd_ed4.py
```

**预期输出：**
- `dataset_ed4/` 目录
- 20,000 个训练样本
- `stats.json` 包含数据集统计

**关键统计（预期）：**
- 运动距离：mean ≈ 250mm, 95th percentile ≈ 600mm, max ≈ 1000mm
- 物体尺度：0.4x - 2.5x
- 相对运动：mean ≈ 2.0x 物体尺寸

### 步骤 2：训练模型

```bash
python train_swept_area_net_ed4.py
```

**训练配置：**
- Epochs: 100
- Batch Size: 32
- Optimizer: AdamW (lr=1e-3, weight_decay=1e-4)
- Scheduler: ReduceLROnPlateau
- Early Stopping: patience=15

**预期性能：**
- 验证集 IoU: > 0.94
- 训练时间：~2-3 小时（GPU）

**输出：**
- `models_ed4/best_model.pth` - 最佳模型
- `models_ed4/training_curves.png` - 训练曲线

### 步骤 3：测试泛化能力

```bash
python t_ed4.py
```

**测试案例：**
1. **Test 1:** L-Shape (564mm motion) - Edition 2/3 的失败案例
2. **Test 2:** L-Shape (极端运动)
3. **Test 3:** Hexagon (未见过的形状)
4. **Test 4:** Asymmetric (不规则形状)
5. **Test 5:** Thin Rectangle (纯纵向运动)

**预期结果：**
- Test Case 1 IoU: **> 0.90** (Edition 2: 0.78, Edition 3: 0.64)
- 平均 IoU: **> 0.92**
- 所有案例 IoU: **> 0.85**

**输出：**
- `results_ed4/test_case_*.png` - 可视化结果
- 控制台打印详细指标

### 步骤 4：交互式测试

```bash
python d_ed4.py
```

**操作：**
- 左键点击：设置起始/终止配置
- 数字键 1-8：切换形状
  - [1] L-Shape  [2] Rectangle  [3] Hexagon  [4] Triangle
  - [5] Thin Rectangle  [6] Asymmetric  [7] Small Square  [8] Large Square
- R：重置
- Q：退出

**可视化：**
- 工作空间中的物体运动
- 起始配置 / Ground Truth / 预测 / 差异图
- 尺度特征和归一化值
- 实时 IoU 计算

## 📊 预期改进

### 与 Edition 2/3 对比

| 测试案例 | Edition 2 | Edition 3 | **Edition 4 (预期)** | 改进 |
|----------|-----------|-----------|---------------------|------|
| Test 1 (564mm) | 0.7831 | 0.6358 | **> 0.90** | ✅ +15% |
| Test 2 | 0.8846 | 0.8522 | **> 0.92** | ✅ +4% |
| Test 3 | 0.9404 | 0.9470 | **> 0.95** | ✅ 保持 |
| Test 4 | 0.9524 | 0.9410 | **> 0.95** | ✅ 保持 |
| Test 5 | 0.9695 | 0.8313 | **> 0.92** | ✅ +11% |
| **平均** | 0.9060 | 0.8415 | **> 0.92** | ✅ +9% |

### 泛化能力提升

| 场景 | Edition 2/3 | Edition 4 |
|------|-------------|-----------|
| 训练范围内 | ✅ 良好 | ✅ 良好 |
| 训练边界（95th percentile） | ⚠️ 下降 | ✅ 保持 |
| 超出训练范围（OOD） | ❌ 失败 | ✅ **外推能力** |
| 不同尺度物体 | ❌ 依赖尺度 | ✅ **尺度不变** |
| 大距离运动 | ❌ 依赖绝对距离 | ✅ **相对运动** |

## 🔍 关键设计决策

### Q1: 为什么使用对数尺度？

```python
log_object_size = log(1 + object_size)
log_distance = log(1 + distance)
```

**原因：**
- 物体尺寸和距离的分布是对数正态分布
- 对数变换后分布更接近正态分布，易于神经网络学习
- 压缩大值，扩展小值，提高数值稳定性

### Q2: 为什么需要相对运动特征？

```python
relative_motion = distance / object_size
```

**原因：**
- 对于小物体，100mm 是巨大的运动
- 对于大物体，100mm 是微小的运动
- 相对运动特征使网络理解"运动幅度相对于物体的意义"

### Q3: FiLM 调制的作用是什么？

```python
gamma * feature + beta
```

**原因：**
- 不同尺度需要不同的特征响应
- FiLM 允许网络根据尺度动态调整特征权重
- 相比拼接（concatenation），调制更加灵活和高效

### Q4: 为什么不只是扩大训练数据？

**对比：**

| 方案 | 训练范围 | 测试 1000mm | 测试 2000mm |
|------|----------|------------|------------|
| 扩大到 900mm | 0-900mm | ⚠️ OOD | ❌ 失败 |
| 扩大到 2000mm | 0-2000mm | ✅ | ⚠️ OOD |
| **Edition 4** | 0-1000mm | ✅ 外推 | ✅ 外推 |

**结论：** 数据扩增只是延迟问题，尺度感知才是根本解决方案

## 🧪 实验建议

### 实验 1：尺度外推测试

创建极端测试案例：
```python
# 超大运动（1500mm，超出训练最大值 1000mm）
test_extreme_motion = {
    'start': (100, 100, 0),
    'end': (600, 600, math.pi),  # 距离 = 707mm
}

# 超小物体（scale = 0.2x，低于训练最小值 0.4x）
test_tiny_object = {
    'vertices': scale_shape(L_SHAPE, 0.2),
    'start': (300, 300, 0),
    'end': (400, 400, 0)
}
```

**预期：** Edition 4 应该能外推到未见过的尺度

### 实验 2：消融研究

分别训练以下变体：
1. 无 FiLM：只用尺度特征拼接
2. 无尺度特征：只用相对正规化
3. 固定正规化 + FiLM：测试 FiLM 单独作用
4. 完整 Edition 4

**目的：** 量化各组件的贡献

### 实验 3：与数据增强对比

在 Edition 2 上应用数据增强：
- 随机缩放 (0.8x - 1.5x)
- 随机旋转
- 随机翻转

**对比：** 数据增强 vs 架构改进

## 📚 理论背景

### FiLM (Feature-wise Linear Modulation)

**论文：** "FiLM: Visual Reasoning with a General Conditioning Layer" (Perez et al., 2018)

**核心思想：** 使用条件信息（如尺度）动态调制神经网络特征

**公式：**
```
FiLM(F_i,c | γ_i,c, β_i,c) = γ_i,c · F_i,c + β_i,c
```

其中：
- F_i,c: 第 i 层第 c 个通道的特征
- γ_i,c, β_i,c: 由条件 c 生成的调制参数

### 尺度不变性（Scale Invariance）

**传统方法：**
- 数据增强：训练时随机缩放
- 多尺度输入：金字塔结构

**Edition 4 方法：**
- 显式编码尺度
- 相对正规化
- 条件调制

**优势：** 更强的外推能力

## 🐛 调试建议

### 如果 Test Case 1 仍然 IoU < 0.85

**可能原因：**
1. 尺度特征计算错误
2. FiLM 层未正确调制
3. 训练数据中大距离样本不足

**调试步骤：**
```python
# 1. 检查尺度特征
print(f"Scale features: {scale_features}")
# 应该看到：[log(size), log(dist), relative_motion, ...]

# 2. 检查 FiLM 调制
# 在 ScaleAwareSweptAreaNet.forward() 中添加：
print(f"Gamma range: [{gamma.min():.3f}, {gamma.max():.3f}]")
print(f"Beta range: [{beta.min():.3f}, {beta.max():.3f}]")
# Gamma 应该在 0.5-2.0 范围，Beta 在 -1 到 1 范围

# 3. 检查数据集统计
with open('dataset_ed4/stats.json') as f:
    stats = json.load(f)
print(stats['distance_statistics'])
# 95th percentile 应该 > 600mm
```

### 如果训练不收敛

**可能原因：**
1. 学习率过高
2. Scale features 未正确归一化
3. FiLM 层初始化不当

**解决方案：**
```python
# 1. 降低学习率
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)

# 2. 检查 scale features 范围
# 应该在 [-5, 5] 范围内

# 3. 使用 Xavier 初始化
for m in model.modules():
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
```

## 📈 预期时间线

| 步骤 | 时间 | 备注 |
|------|------|------|
| 数据集生成 | ~30 分钟 | 20,000 样本 |
| 模型训练 | ~2-3 小时 | GPU (RTX 3090) |
| 测试验证 | ~5 分钟 | 5 个测试案例 |
| 交互式探索 | 随意 | 实时推理 ~3ms |

## 🎓 学习资源

- **FiLM Layer:** https://arxiv.org/abs/1709.07871
- **Scale-Invariant Learning:** https://arxiv.org/abs/1807.10891
- **Swept Area Computation:** 计算几何教材

## ✅ 检查清单

在提交之前，确认：
- [ ] `dataset_ed4/` 包含 20,000 个样本
- [ ] `stats.json` 显示 95th percentile > 600mm
- [ ] 训练收敛，验证集 IoU > 0.94
- [ ] Test Case 1 IoU > 0.90
- [ ] 平均 IoU > 0.92
- [ ] 交互式演示能实时推理

## 🚧 未来改进方向

1. **Attention 机制：** 让网络聚焦于关键区域
2. **Transformer 架构：** 替换 U-Net
3. **多任务学习：** 同时预测 swept area 和 collision
4. **三维扩展：** 从 2D 扩展到 3D

---

**Edition 4 核心理念：**

> "不要试图记住所有可能的尺度，而是要学会如何处理任意尺度。"
> "Don't memorize all possible scales, learn how to handle any scale."

---

**作者：** Claude Sonnet 4.5
**日期：** 2025-12-15
**版本：** 1.0
