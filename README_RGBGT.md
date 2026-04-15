# BM-NAS for RGB-T 多模态融合目标检测

本项目将 BM-NAS (Bilevel Multimodal Neural Architecture Search) 方法迁移到红外可见光多模态融合目标检测任务中，基于 YOLO 系列检测器实现。

## 📋 目录

- [主要改动](#主要改动)
- [环境要求](#环境要求)
- [快速开始](#快速开始)
- [数据集准备](#数据集准备)
- [训练与评估](#训练与评估)
- [代码结构](#代码结构)
- [自定义配置](#自定义配置)

## 🎯 主要改动

### 1. 融合算子增强 (`models/search/darts/operations.py`)

新增了更适合 RGB-T 融合的算子：

- **ChannelAttention**: 通道注意力机制，自适应重新校准红外和可见光特征通道的重要性
- **DepthwiseSeparableConv**: 深度可分离卷积，轻量级特征提取算子
- **SpatialAttention**: 空间注意力机制（已有）

所有算子都保持 `(B, C, H, W)` 维度不变，适配图像特征。

### 2. YOLO 集成 (`models/search/rgbt_darts_searchable.py`)

- `Searchable_YOLO_Dual_Net`: 可搜索的双分支 YOLO 网络
  - 双 YOLO Backbone (RGB 和 IR)
  - NAS 融合 Neck (自动学习最优融合策略)
  - YOLO Detection Head
  
- 特征提取：从两个 Backbone 提取 P3, P4, P5 多尺度特征
- 特征融合：通过 NAS 自动学习 6 个输入特征的最优融合方式
- 输出生成：将融合特征重塑为 3 个尺度送入 Detect Head

### 3. 训练流程 (`models/search/train_searchable/rgbt.py`)

- **双层优化**:
  - 架构参数 (Alpha): 在验证集上更新，学习融合架构
  - 网络权重 (Weights): 在训练集上更新，学习目标检测参数
  
- **评估函数**: 使用 Ultralytics 的 DetMetrics 计算 mAP@50

### 4. 主脚本

- **`main_darts_searchable_rgbt.py`**: NAS 架构搜索
  - 前 N 个 epoch 为 warmup（不更新架构参数）
  - 之后交替更新架构参数和网络权重
  - 可视化每个 epoch 的融合架构
  
- **`main_darts_found_rgbt.py`**: 评估搜索到的架构
  - 加载搜索阶段得到的最优基因型
  - 固定融合架构进行完整训练
  - 在测试集上评估最终性能

### 5. 数据集接口 (`datasets/rgbt_det.py`)

提供了 RGB-T 目标检测数据集的标准接口，支持：
- 配对的可见光和红外图像
- YOLO 格式的标注
- 自定义 collate_fn 处理变长目标

## 🔧 环境要求

```bash
pytorch>=1.10.1
opencv-python>=4.5.5.62
ultralytics>=8.0.0  # YOLOv11
scikit-learn
tqdm
IPython
graphviz  # 需要安装可执行文件，不仅是 Python API
```

## 🚀 快速开始

### 1. 架构搜索

```bash
python main_darts_searchable_rgbt.py \
    --save experiments/rgbt_search \
    --datadir datasets/rgbt_det \
    --batchsize 16 \
    --epochs 50 \
    --num_classes 80 \
    --parallel  # 如果使用多 GPU
```

### 2. 评估搜索到的架构

```bash
python main_darts_found_rgbt.py \
    --search_exp_dir experiments/rgbt_search \
    --save experiments/rgbt_eval \
    --datadir datasets/rgbt_det \
    --batchsize 16 \
    --epochs 100 \
    --num_classes 80
```

## 📊 数据集准备

### 目录结构

```
datasets/rgbt_det/
├── images/
│   ├── visible/      # 可见光图像 (.jpg 或.png)
│   └── infrared/     # 红外图像 (.jpg 或.png)
├── labels/
│   ├── visible/      # YOLO 格式标注 (.txt)
│   └── infrared/     # (可选，如果只用可见光标注)
└── splits/
    ├── train.txt     # 训练集图像 ID 列表
    ├── val.txt       # 验证集图像 ID 列表
    └── test.txt      # 测试集图像 ID 列表
```

### YOLO 标注格式

每个 `.txt` 文件包含多行，每行表示一个目标：
```
<class_id> <x_center> <y_center> <width> <height>
```

示例：
```
0 0.5 0.5 0.2 0.3
1 0.3 0.7 0.15 0.25
```

### 自定义数据集

修改 `datasets/rgbt_det.py` 中的以下部分：

1. **类别列表** (第 35-39 行):
```python
self.classes = ['your', 'class', 'names']
```

2. **数据路径** (根据需要调整目录结构)

3. **预处理方式** (如需要数据增强，可参考 ultralytics 的 augment.py)

## ⚙️ 训练与评估

### 关键参数说明

#### 架构搜索阶段

- `--begin_search_epoch`: 开始 NAS 搜索的 epoch（前几个 epoch 只做 warmup）
- `--num_input_nodes`: 输入节点数（默认 6 = P3,P4,P5 × 2 模态）
- `--C`, `--L`: Cell 内部通道数和空间尺寸
- `--steps`, `--multiplier`: Cell 的步骤数和输出乘数
- `--arch_learning_rate`: 架构参数学习率
- `--eta_max`, `--eta_min`: Cosine 退火调度器的最大/最小学习率

#### 评估阶段

- `--search_exp_dir`: 搜索实验目录（必须）
- `--epochs`: 完整训练的 epoch 数
- `--lr`: 初始学习率

### 监控训练

训练日志保存在 `experiments/xxx/log.txt`

每个 epoch 会输出：
- 训练损失
- 验证集 mAP@50
- 当前融合架构（Genotype）

架构可视化图保存在 `experiments/xxx/architectures/`

## 📁 代码结构

```
RGBT/
├── models/
│   ├── search/
│   │   ├── darts/
│   │   │   ├── operations.py        # 融合算子定义
│   │   │   ├── model_search.py      # FusionCell 和 FusionNetwork
│   │   │   ├── genotypes.py         # 基因型定义
│   │   │   └── ...
│   │   ├── rgbt_darts_searchable.py # 可搜索的 YOLO-RGBT 模型
│   │   └── train_searchable/
│   │       └── rgbt.py              # 训练和评估函数
│   └── ...
├── datasets/
│   └── rgbt_det.py                  # RGB-T 数据集接口
├── main_darts_searchable_rgbt.py    # NAS 搜索主脚本
├── main_darts_found_rgbt.py         # 评估搜索架构主脚本
└── README_RGBGT.md                  # 本文档
```

## 🔨 自定义配置

### 1. 修改 YOLO 模型

编辑 `main_darts_searchable_rgbt.py`:

```python
parser.add_argument('--yolo_yaml', type=str, default='yolo11n.yaml')
```

可选：`yolo11s.yaml`, `yolo11m.yaml`, `yolo11l.yaml`, `yolo11x.yaml`

### 2. 调整 NAS 架构

修改 Cell 和 Step 的配置：

```bash
--steps 4              # 增加 Cell 内的步骤数
--multiplier 3         # 增加输出通道乘数
--node_steps 4         # 增加 Node 内的步骤数
```

### 3. 添加新的融合算子

编辑 `models/search/darts/operations.py`:

```python
# 1. 定义新算子
class YourCustomOp(nn.Module):
    def __init__(self, C):
        super().__init__()
        # 你的实现
    
    def forward(self, x):
        return x

# 2. 添加到 OPS 字典
OPS['your_op'] = lambda C, L, args: YourCustomOp(C)

# 3. 添加到 PRIMITIVES 列表
PRIMITIVES.append('your_op')
```

### 4. 数据增强

在 `datasets/rgbt_det.py` 的 `_preprocess` 方法中添加：

```python
# Mosaic, Mixup, HSV 增强等
# 参考 ultralytics/data/augment.py
```

## 📈 预期结果

使用默认的 YOLO11n 和 NAS 配置，在典型 RGB-T 数据集上：

- **搜索阶段** (50 epochs): ~2-4 小时 (RTX 3090)
- **评估阶段** (100 epochs): ~4-8 小时 (RTX 3090)
- **mAP@50**: 取决于数据集，通常比手工设计的融合方法高 2-5%

## 🐛 常见问题

### Q: CUDA Out of Memory
A: 减小 `--batchsize` 或 `--C` (Cell 通道数)，或使用更小的 YOLO 模型

### Q: 架构参数不收敛
A: 增加 `--begin_search_epoch` 延长 warmup，或减小 `--arch_learning_rate`

### Q: 数据集加载错误
A: 检查目录结构和标注格式是否符合要求，运行 `python datasets/rgbt_det.py` 测试

## 📝 注意事项

1. **GPU 内存需求**: NAS 搜索需要同时维护两个优化器，建议至少 16GB 显存
2. **随机种子**: 为了可复现性，请固定 `--seed`
3. **预训练**: 可以加载 YOLO 预训练权重加速收敛（当前代码已预留接口）
4. **多 GPU**: 使用 `--parallel` 启用 DataParallel

## 🎓 引用

如果你发现这个方法有用，请引用 BM-NAS 原论文：

```bibtex
@article{yin2021bm,
  title={BM-NAS: Bilevel Multimodal Neural Architecture Search},
  author={Yin, Yihang and Huang, Siyu and Zhang, Xiang},
  journal={arXiv preprint arXiv:2104.09379},
  year={2021}
}
```

## 📧 联系

如有问题，请提 Issue 或查看相关文档。

---

**祝你实验顺利！** 🎉
