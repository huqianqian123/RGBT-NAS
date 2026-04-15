# BM-NAS for RGB-T 目标检测 - 配置参考

## 🎯 不同规模的推荐配置

### 小型配置 (快速测试/调试)

```bash
# 适合：快速验证 pipeline，调试代码
# GPU 需求：单卡 RTX 3060 (12GB)
# 搜索时间：~30 分钟
# 评估时间：~1 小时

python main_darts_searchable_rgbt.py \
    --save experiments/rgbt_small_search \
    --datadir datasets/rgbt_det \
    --batchsize 8 \
    --epochs 20 \
    --num_classes 10 \
    --yolo_yaml yolo11n.yaml \
    --begin_search_epoch 3 \
    --C 64 \
    --L 20 \
    --steps 2 \
    --multiplier 2 \
    --arch_learning_rate 3e-4 \
    --eta_max 0.005 \
    --seed 42

python main_darts_found_rgbt.py \
    --search_exp_dir experiments/rgbt_small_search \
    --save experiments/rgbt_small_eval \
    --batchsize 8 \
    --epochs 50 \
    --num_classes 10 \
    --lr 0.01 \
    --seed 42
```

### 中型配置 (标准实验)

```bash
# 适合：正式实验，论文结果
# GPU 需求：双卡 RTX 3090 (24GB×2)
# 搜索时间：~3-4 小时
# 评估时间：~6-8 小时

python main_darts_searchable_rgbt.py \
    --save experiments/rgbt_medium_search \
    --datadir datasets/rgbt_det \
    --batchsize 16 \
    --epochs 50 \
    --num_classes 80 \
    --yolo_yaml yolo11n.yaml \
    --begin_search_epoch 5 \
    --C 128 \
    --L 40 \
    --steps 2 \
    --multiplier 2 \
    --node_steps 3 \
    --node_multiplier 3 \
    --arch_learning_rate 3e-4 \
    --eta_max 0.01 \
    --weight_decay 3e-4 \
    --parallel \
    --seed 42

python main_darts_found_rgbt.py \
    --search_exp_dir experiments/rgbt_medium_search \
    --save experiments/rgbt_medium_eval \
    --batchsize 16 \
    --epochs 100 \
    --num_classes 80 \
    --yolo_yaml yolo11n.yaml \
    --lr 0.01 \
    --momentum 0.9 \
    --Ti 10 \
    --Tm 2 \
    --parallel \
    --seed 42
```

### 大型配置 (SOTA 追求)

```bash
# 适合：追求最佳性能，完整实验
# GPU 需求：4 卡 RTX 3090/A100 (24GB×4 或 40GB×4)
# 搜索时间：~8-12 小时
# 评估时间：~12-18 小时

python main_darts_searchable_rgbt.py \
    --save experiments/rgbt_large_search \
    --datadir datasets/rgbt_det \
    --batchsize 24 \
    --epochs 80 \
    --num_classes 80 \
    --yolo_yaml yolo11m.yaml \
    --begin_search_epoch 10 \
    --C 192 \
    --L 40 \
    --steps 4 \
    --multiplier 3 \
    --node_steps 4 \
    --node_multiplier 4 \
    --arch_learning_rate 5e-4 \
    --eta_max 0.02 \
    --weight_decay 1e-4 \
    --parallel \
    --seed 42

python main_darts_found_rgbt.py \
    --search_exp_dir experiments/rgbt_large_search \
    --save experiments/rgbt_large_eval \
    --batchsize 24 \
    --epochs 150 \
    --num_classes 80 \
    --yolo_yaml yolo11m.yaml \
    --lr 0.02 \
    --momentum 0.9 \
    --weight_decay 1e-4 \
    --Ti 15 \
    --Tm 3 \
    --parallel \
    --seed 42
```

## 🔧 关键参数调优指南

### 1. 学习率调整

**搜索阶段**:
- `--arch_learning_rate`: 架构参数学习率
  - 太小 (1e-5): 架构收敛慢，可能陷入局部最优
  - 太大 (1e-3): 架构不稳定，震荡
  - 推荐：3e-4 ~ 5e-4

- `--eta_max`: 网络权重最大学习率
  - YOLO 默认：0.01 ~ 0.02
  - 小数据集：0.005 ~ 0.01
  - 大数据集：0.01 ~ 0.03

**评估阶段**:
- `--lr`: 初始学习率
  - 推荐：0.01 ~ 0.02 (SGD with Momentum)

### 2. NAS 架构参数

- `--steps`: Cell 中的步骤数
  - 越多 = 更复杂的融合策略，但训练更慢
  - 推荐：2-4

- `--multiplier`: Cell 输出通道乘数
  - 越大 = 融合特征维度越高
  - 推荐：2-3

- `--C`: Cell 内部通道数
  - 越大 = 更强的表示能力，但需要更多显存
  - 推荐：64 (小) / 128 (中) / 192 (大)

- `--L`: Cell 内部空间尺寸
  - 应该与输入特征的平均尺寸匹配
  - 推荐：20 (小图) / 40 (中等) / 60 (大图)

### 3. Warmup 策略

- `--begin_search_epoch`: 开始 NAS 搜索的 epoch
  - 作用：先训练网络权重，使架构参数更新更稳定
  - 推荐：总 epoch 的 10%-20%
  - 例如：50 epochs → begin_search_epoch=5-10

### 4. Batch Size 与显存

经验公式（以 YOLO11n 为例）:
- 单卡 12GB: batch_size ≤ 8
- 单卡 24GB: batch_size ≤ 16
- 双卡 24GB: batch_size ≤ 32 (使用--parallel)
- 4 卡 24GB: batch_size ≤ 64 (使用--parallel)

如果 OOM (Out Of Memory):
1. 减小 `--batchsize`
2. 减小 `--C` (Cell 通道数)
3. 使用更小的 YOLO 模型 (yolo11n vs yolo11m)
4. 减小 `--L` (空间尺寸)

## 📊 不同 YOLO 版本对比

| 模型 | 参数量 | 速度 | 精度 | 推荐场景 |
|------|--------|------|------|----------|
| yolo11n | 2.6M | 最快 | 基准 | 实时应用，资源受限 |
| yolo11s | 9.4M | 快 | +2-3% | 平衡速度与精度 |
| yolo11m | 20.1M | 中等 | +5-7% | 标准实验 |
| yolo11l | 25.3M | 较慢 | +8-10% | 追求高精度 |
| yolo11x | 56.9M | 慢 | +10-12% | SOTA 追求 |

## 🎨 数据增强建议

在 `datasets/rgbt_det.py` 中添加以下增强：

```python
def _preprocess(self, img):
    # 1. Random Horizontal Flip
    if random.random() > 0.5:
        img = cv2.flip(img, 1)
    
    # 2. Color Jitter (仅对 RGB，IR 通常不需要)
    img = self._color_jitter(img)
    
    # 3. Mosaic Augmentation (强烈推荐)
    # 参考 ultralytics.data.augment.mosaic
    
    # 4. Resize
    img = cv2.resize(img, (self.img_size, self.img_size))
    
    # 5. Normalize
    img = img.astype(np.float32) / 255.0
    
    # 6. HWC to CHW
    img = torch.from_numpy(img.transpose((2, 0, 1)))
    
    return img
```

## 🏷️ 常见数据集配置

### COCO (80 类)

```bash
--num_classes 80
--epochs 100
--batchsize 16
```

### Pascal VOC (20 类)

```bash
--num_classes 20
--epochs 80
--batchsize 24
```

### 自定义小数据集 (<1000 张)

```bash
--num_classes <你的类别数>
--epochs 50
--batchsize 8
--begin_search_epoch 3
--small_dataset
```

## ⚡ 训练加速技巧

1. **混合精度训练** (Mixed Precision):
```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

with autocast():
    preds = model(inputs)
    loss = criterion(preds, targets)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

2. **多 GPU 数据并行**:
```bash
--parallel  # 自动使用所有可用 GPU
```

3. **增加 num_workers**:
```bash
--num_workers 16  # 根据你的 CPU 核心数调整
```

## 🐛 Troubleshooting

### 问题 1: 架构参数不收敛
- 现象：验证集 mAP 波动大
- 解决：
  - 增加 `--begin_search_epoch`
  - 减小 `--arch_learning_rate`
  - 检查数据质量

### 问题 2: CUDA Out of Memory
- 解决：
  - 减小 `--batchsize`
  - 减小 `--C` 和 `--L`
  - 使用更小的 YOLO 模型

### 问题 3: 训练 Loss 不下降
- 检查：
  - 标注格式是否正确
  - 学习率是否太小
  - 数据预处理是否一致

---

**祝实验顺利！** 如有问题请参考 README_RGBGT.md 或提 Issue。
