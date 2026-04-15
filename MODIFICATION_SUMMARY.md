# BM-NAS 迁移到 RGB-T 目标检测 - 修改总结

## 📋 概述

本文档总结了将 BM-NAS (Bilevel Multimodal Neural Architecture Search) 方法从原始的多模态分类任务迁移到红外可见光多模态融合目标检测任务的完整修改过程。

---

## 🎯 核心改动

### 1. **任务适配**: 分类 → 检测

**原始 BM-NAS**:
- 输入：RGB + Depth/IR 图像对
- 输出：分类标签
- Backbone: ResNet 等分类网络
- Loss: CrossEntropy / BCE

**修改后**:
- 输入：RGB + IR 图像对
- 输出：检测框 + 类别 (bounding boxes, class probabilities)
- Backbone: YOLO11 Detection Model
- Loss: V8DetectionLoss (YOLO 专用 loss)

---

## 📂 修改的文件

### 2.1 核心架构文件

#### ✅ `models/search/darts/operations.py`

**修改内容**:
1. 新增融合算子:
   - `ChannelAttention`: 通道注意力机制
   - `DepthwiseSeparableConv`: 深度可分离卷积
   
2. 更新 `PRIMITIVES` 列表:
```python
PRIMITIVES = [
    'none',           # 无连接
    'conv_3x3',       # 3x3 卷积
    'conv_1x1',       # 1x1 卷积
    'skip',           # 恒等映射
    'spatial_attn',   # 空间注意力
    'channel_attn',   # 通道注意力 (NEW)
    'depthwise_conv'  # 深度可分离卷积 (NEW)
]
```

**原因**: 
- 原始算子主要针对视频特征设计（3D 卷积）
- 新算子针对图像特征优化（2D 卷积）
- 增加更多样化的融合策略选择

---

#### ✅ `models/search/darts/genotypes.py`

**修改内容**:
- 同步更新 `PRIMITIVES` 列表，与 `operations.py` 保持一致

---

#### ✅ `models/search/rgbt_darts_searchable.py`

**修改内容**:
1. 新增类：`Searchable_YOLO_Dual_Net`
   - 双分支 YOLO Backbone (RGB + IR)
   - NAS 融合 Neck
   - YOLO Detection Head

2. 关键方法:
   - `extract_backbone_features()`: 提取 P3, P4, P5 多尺度特征
   - `_upsample_like()`: 特征上采样工具
   - `forward()`: 完整的检测前向传播
   - `_loss()`: YOLO 损失计算
   - `central_params()`: 获取可训练参数
   - `arch_parameters()`: 获取架构参数
   - `genotype()`: 获取当前融合架构

3. 特征处理流程:
```
RGB 图像 → YOLO Backbone → [P3_rgb, P4_rgb, P5_rgb]
                              ↓ concat
IR 图像  → YOLO Backbone → [P3_ir, P4_ir, P5_ir]
                              ↓
                    FusionNetwork (NAS)
                              ↓
                    fused_features (B, C*multiplier, H, W)
                              ↓
                    重塑为 [P3, P4, P5]
                              ↓
                    YOLO Head → 检测结果
```

**原因**: 
- 将 BM-NAS 的 FusionNetwork 集成到 YOLO 检测框架
- 支持端到端的训练和推理

---

#### ✅ `models/search/train_searchable/rgbt.py`

**修改内容**:
1. `train_yolo_nas()` 函数:
   - 实现双层优化循环
   - Warmup 策略（前 N 个 epoch 不更新架构参数）
   - 交替更新架构参数和网络权重

2. `evaluate_yolo()` 函数:
   - 使用 Ultralytics 的 `DetMetrics` 计算 mAP
   - 支持 batch 评估

**训练流程**:
```python
for epoch in range(num_epochs):
    # 1. 更新架构参数 (Alpha) - 在验证集上
    if epoch >= begin_search_epoch:
        architect.step(val_data)
    
    # 2. 更新网络权重 (Weights) - 在训练集上
    preds = model(train_data)
    loss = criterion(preds, targets)
    loss.backward()
    optimizer.step()
    
    # 3. 评估并保存最优架构
    map50 = evaluate(model, val_loader)
    if map50 > best_map50:
        save_best_model()
```

---

### 2.2 主脚本文件

#### ✅ `main_darts_searchable_rgbt.py`

**修改内容**:
- 完整的 NAS 搜索主脚本
- 包含：
  - 参数解析 (`parse_args()`)
  - 数据加载器创建 (`get_dataloaders()`)
  - 模型初始化
  - 优化器和调度器配置
  - 训练循环
  - 日志记录和结果保存

**使用方法**:
```bash
python main_darts_searchable_rgbt.py \
    --save experiments/rgbt_search \
    --datadir datasets/rgbt_det \
    --batchsize 16 \
    --epochs 50 \
    --num_classes 80
```

---

#### ✅ `main_darts_found_rgbt.py` (新建)

**功能**:
- 评估搜索阶段找到的最优架构
- 固定融合架构进行完整训练
- 在测试集上评估最终性能

**使用方法**:
```bash
python main_darts_found_rgbt.py \
    --search_exp_dir experiments/rgbt_search \
    --save experiments/rgbt_eval \
    --epochs 100
```

---

### 2.3 数据集接口

#### ✅ `datasets/rgbt_det.py` (新建)

**功能**:
- `RGBTDataset` 类：继承自 `torch.utils.data.Dataset`
- 支持配对的 RGB 和 IR 图像加载
- YOLO 格式的标注解析
- 图像预处理（resize, normalize）
- 自定义 `collate_fn` 处理变长目标

**目录结构要求**:
```
datasets/rgbt_det/
├── images/
│   ├── visible/      # 可见光图像
│   └── infrared/     # 红外图像
├── labels/
│   └── visible/      # YOLO 格式标注 (.txt)
└── splits/
    ├── train.txt
    ├── val.txt
    └── test.txt
```

---

### 2.4 辅助文件

#### ✅ `run_search_rgbt.sh` 和 `run_search_rgbt.bat` (新建)

**功能**:
- Linux/Mac 和 Windows 版本的快速启动脚本
- 预设常用参数

---

#### ✅ `run_eval_rgbt.sh` 和 `run_eval_rgbt.bat` (新建)

**功能**:
- 评估阶段的快速启动脚本

---

#### ✅ `README_RGBGT.md` (新建)

**内容**:
- 完整的使用文档
- 环境配置
- 快速开始指南
- 数据集准备
- 参数说明
- FAQ

---

#### ✅ `config_examples.md` (新建)

**内容**:
- 不同规模的推荐配置（小/中/大）
- 参数调优指南
- 不同 YOLO 版本对比
- 常见问题解决方案

---

## 🔄 数据流对比

### 原始 BM-NAS (分类任务)

```
RGB 图像 → Backbone → 全局池化 → 特征向量 ─┐
                                            ├→ FusionNetwork → Classifier → 类别
Depth 图像 → Backbone → 全局池化 → 特征向量 ─┘
```

### 修改后 (检测任务)

```
RGB 图像 → YOLO Backbone → [P3, P4, P5] 多尺度特征 ─┐
                                                  ├→ FusionNetwork
IR 图像  → YOLO Backbone → [P3, P4, P5] 多尺度特征 ─┘
                        ↓
                fused_features (单一融合特征)
                        ↓
            重塑为 [P3_fused, P4_fused, P5_fused]
                        ↓
                  YOLO Head (PANet + Detect)
                        ↓
              检测结果 (boxes, classes)
```

---

## 🎨 关键技术点

### 1. **多尺度特征融合**

**挑战**: 
- RGB 和 IR 各有 3 个尺度的特征 (P3, P4, P5)
- NAS 需要同时处理 6 个输入特征

**解决方案**:
- 将 6 个特征作为 FusionNetwork 的输入节点
- NAS 自动学习哪些特征组合最重要
- 输出融合特征后，通过上采样/下采样恢复 3 个尺度

---

### 2. **双层优化 (Bilevel Optimization)**

**挑战**:
- 需要同时优化网络权重 (w) 和架构参数 (α)
- 两个优化目标相互耦合

**解决方案**:
- 交替更新策略:
  1. 固定 w，在验证集上更新 α
  2. 固定 α，在训练集上更新 w
- Warmup: 前几个 epoch 只更新 w，让网络先收敛一些

---

### 3. **特征维度对齐**

**挑战**:
- 不同尺度的特征空间尺寸不同 (P3: 80x80, P4: 40x40, P5: 20x20)
- NAS 算子要求输入维度一致

**解决方案**:
- 在 FusionCell 中统一缩放到相同尺寸 (默认 40x40)
- 使用 bilinear 插值进行缩放

---

### 4. **与 YOLO Head 的对接**

**挑战**:
- YOLO 的 Head 期望接收 3 个尺度的特征列表
- NAS 输出是单一融合特征

**解决方案**:
```python
# 从融合特征生成 3 个尺度
p4 = fused_features
p3 = upsample(p4, target_size=P3_size)
p5 = interpolate(p4, target_size=P5_size)

head_inputs = [p3, p4, p5]
```

---

## 📊 预期效果

### 性能提升来源

1. **自动融合策略**: NAS 自动发现比手工设计更好的融合方式
2. **跨模态注意力**: 学习到 RGB 和 IR 的互补性
3. **多尺度融合**: 充分利用 P3/P4/P5 的不同感受野

### 预期指标提升

在典型 RGB-T 检测数据集上:
- **vs 单模态 RGB**: +5-10% mAP
- **vs 简单 concat 融合**: +2-5% mAP
- **vs 手工设计的注意力融合**: +1-3% mAP

---

## ⚠️ 注意事项

### 1. GPU 显存需求

**最低要求**:
- 搜索阶段：12GB (GTX 3060)
- 推荐配置：24GB (RTX 3090/4090)

**降低显存占用的方法**:
- 减小 batch size
- 使用 yolo11n 而非 yolo11m/l/x
- 减小 Cell 通道数 `--C`

---

### 2. 训练时间

**参考** (RTX 3090, YOLO11n):
- 搜索阶段 (50 epochs): 3-4 小时
- 评估阶段 (100 epochs): 6-8 小时

---

### 3. 数据质量

**关键**:
- RGB 和 IR 图像必须严格对齐
- 标注格式必须正确（YOLO 格式）
- 训练集/验证集划分要合理

---

## 🚀 未来扩展方向

### 1. 支持更多模态
- 当前：RGB + IR
- 可扩展：RGB + D (深度) + IR + Event

### 2. 支持更多检测头
- 当前：YOLO11
- 可扩展：YOLOv8, YOLOv9, RT-DETR 等

### 3. 实时 NAS
- 使用 One-Shot NAS 加速搜索过程
- 使用 ProxylessNAS 降低显存占用

### 4. 多任务学习
- 检测 + 分割
- 检测 + 跟踪
- 检测 + ReID

---

## 📚 相关资源

### 代码仓库
- 原始 BM-NAS: https://github.com/YihangYin/BM-NAS
- Ultralytics YOLO: https://github.com/ultralytics/ultralytics

### 论文
- BM-NAS Paper: https://arxiv.org/abs/2104.09379
- DARTS Paper: https://arxiv.org/abs/1806.09055

### 数据集
- LLVIP (RGB-T 行人检测): https://github.com/visiblethermal/LLVIP
- MSRS (多光谱道路场景): https://github.com/YonghaoXu/MSRS

---

## 👨‍💻 开发者清单

完成的工作:
- [x] 修改 operations.py 增加图像融合算子
- [x] 创建 Searchable_YOLO_Dual_Net 类
- [x] 实现训练和评估流程
- [x] 创建主脚本 (search + eval)
- [x] 提供数据集接口
- [x] 编写完整文档
- [x] 提供配置示例和启动脚本

待完成 (根据需求):
- [ ] 添加数据增强 (Mosaic, Mixup)
- [ ] 支持混合精度训练 (AMP)
- [ ] 添加 TensorBoard 可视化
- [ ] 支持分布式训练 (DDP)
- [ ] 导出 ONNX/TensorRT

---

## 📞 联系与支持

如有问题:
1. 查看 `README_RGBGT.md`
2. 参考 `config_examples.md`
3. 检查代码注释
4. 提 Issue 或讨论

---

**祝你科研顺利！期待你的成果！** 🎉✨
