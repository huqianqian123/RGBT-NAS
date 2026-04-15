# 🚀 BM-NAS for RGB-T 快速参考卡

## 📦 环境安装

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install ultralytics opencv-python scikit-learn tqdm IPython graphviz
```

---

## ⚡ 5 分钟快速开始

### Step 1: 准备数据 (使用 Dummy 数据测试)

```bash
# 无需手动准备，代码会自动创建 dummy dataset 用于测试
```

### Step 2: 运行 NAS 搜索

```bash
# Windows
run_search_rgbt.bat

# Linux/Mac
bash run_search_rgbt.sh
```

或手动运行:
```bash
python main_darts_searchable_rgbt.py --save test_exp --batchsize 4 --epochs 5 --small_dataset
```

### Step 3: 评估架构

```bash
# Windows
run_eval_rgbt.bat experiments/test_exp

# Linux/Mac
bash run_eval_rgbt.sh experiments/test_exp
```

---

## 🎯 常用命令速查

### 基础搜索
```bash
python main_darts_searchable_rgbt.py \
    --save exps/base_search \
    --datadir data/rgbt \
    --batchsize 16 \
    --epochs 50 \
    --num_classes 80
```

### 基础评估
```bash
python main_darts_found_rgbt.py \
    --search_exp_dir exps/base_search \
    --save exps/base_eval \
    --epochs 100
```

### 多 GPU 训练
```bash
python main_darts_searchable_rgbt.py \
    --save exps/multi_gpu \
    --parallel \
    --batchsize 32
```

### 快速调试
```bash
python main_darts_searchable_rgbt.py \
    --save exps/debug \
    --batchsize 2 \
    --epochs 3 \
    --small_dataset
```

---

## 🔧 核心参数速查

| 参数 | 含义 | 推荐值 | 备注 |
|------|------|--------|------|
| `--batchsize` | 批次大小 | 16 | 根据显存调整 |
| `--epochs` | 训练轮数 | 50 (搜索) / 100 (评估) | - |
| `--num_classes` | 类别数 | 80 (COCO) | 根据数据集 |
| `--yolo_yaml` | YOLO 模型 | yolo11n.yaml | n/s/m/l/x |
| `--begin_search_epoch` | NAS 开始 epoch | 5 | warmup 轮数 |
| `--arch_learning_rate` | 架构学习率 | 3e-4 | 不要太大 |
| `--eta_max` | 最大学习率 | 0.01 | YOLO 默认 |
| `--C` | Cell 通道数 | 128 | 大=更强但更吃显存 |
| `--L` | Cell 空间尺寸 | 40 | 匹配特征尺寸 |
| `--steps` | Cell 步骤数 | 2 | 2-4 |
| `--multiplier` | 输出乘数 | 2 | 2-3 |
| `--parallel` | 多 GPU | (flag) | 有就多卡 |
| `--seed` | 随机种子 | 42 | 可复现性 |

---

## 📊 文件结构速览

```
RGBT/
├── models/search/
│   ├── darts/
│   │   ├── operations.py        # ✏️ 融合算子
│   │   ├── model_search.py      # NAS 核心
│   │   └── genotypes.py         # 架构定义
│   ├── rgbt_darts_searchable.py # ✏️ YOLO-RGBT 模型
│   └── train_searchable/
│       └── rgbt.py              # ✏️ 训练逻辑
├── datasets/
│   └── rgbt_det.py              # 🆕 数据集接口
├── main_darts_searchable_rgbt.py # ✏️ 搜索主脚本
├── main_darts_found_rgbt.py      # 🆕 评估主脚本
├── README_RGBGT.md               # 📖 详细文档
├── config_examples.md            # 📋 配置示例
└── MODIFICATION_SUMMARY.md       # 📝 修改总结
```

**图例**: 🆕 新建 | ✏️ 修改 | 📖 文档

---

## 🐛 故障排除速查

### ❌ CUDA Out of Memory
```bash
# 解决：减小 batch size 和模型
--batchsize 8
--yolo_yaml yolo11n.yaml
--C 64
```

### ❌ 架构不收敛
```bash
# 解决：延长 warmup，降低架构学习率
--begin_search_epoch 10
--arch_learning_rate 1e-4
```

### ❌ Loss 不下降
```bash
# 检查：
1. 标注格式是否正确
2. 学习率是否太小 (--lr 0.01)
3. 数据是否正确加载
```

### ❌ mAP 很低 (<10%)
```bash
# 可能原因:
1. 训练不充分 → 增加 epochs
2. 数据有问题 → 检查标注
3. 类别数不对 → 检查 --num_classes
```

---

## 📈 训练监控

### 查看日志
```bash
# Linux/Mac
tail -f experiments/xxx/log.txt

# Windows
Get-Content experiments/xxx/log.txt -Wait
```

### 关键指标
- `Train Loss`: 应该逐渐下降
- `mAP@50`: 应该逐渐上升
- `Genotype`: 每个 epoch 的融合架构

---

## 💾 数据准备清单

### 必须的文件
- [ ] RGB 图像 (`images/visible/`)
- [ ] IR 图像 (`images/infrared/`)
- [ ] YOLO 标注 (`labels/visible/*.txt`)
- [ ] 数据划分 (`splits/train.txt`, `val.txt`, `test.txt`)

### 标注格式检查
```bash
# 每个 .txt 文件应该包含:
<class_id> <x_center> <y_center> <width> <height>
# 例如:
0 0.5 0.5 0.2 0.3
1 0.3 0.7 0.15 0.25
```

---

## 🎓 典型配置组合

### 配置 A: 快速测试
```bash
--batchsize 4
--epochs 10
--yolo_yaml yolo11n.yaml
--C 64
--small_dataset
```
⏱️ ~30 分钟 | 💾 ~4GB 显存

### 配置 B: 标准实验
```bash
--batchsize 16
--epochs 50/100
--yolo_yaml yolo11n.yaml
--C 128
--parallel
```
⏱️ ~10 小时 | 💾 ~12GB 显存

### 配置 C: 完整 SOTA
```bash
--batchsize 24
--epochs 80/150
--yolo_yaml yolo11m.yaml
--C 192
--steps 4
--multiplier 3
--parallel
```
⏱️ ~24 小时 | 💾 ~20GB 显存

---

## 📞 帮助资源

| 问题类型 | 查看文件 |
|----------|----------|
| 入门教程 | `README_RGBGT.md` |
| 参数调优 | `config_examples.md` |
| 修改细节 | `MODIFICATION_SUMMARY.md` |
| 代码注释 | 各 `.py` 文件内注释 |

---

## 🎯 检查清单 (使用前必读)

### 运行前检查
- [ ] GPU 显存足够 (≥12GB 推荐)
- [ ] 已安装所有依赖
- [ ] 数据集目录结构正确
- [ ] 标注格式正确

### 运行中监控
- [ ] Loss 是否正常下降
- [ ] mAP 是否合理 (>30% 对于大多数数据集)
- [ ] 显存占用是否稳定
- [ ] 没有报错信息

### 运行后验证
- [ ] 生成了 `best_model.pt`
- [ ] 生成了 `best_genotype.pkl`
- [ ] 日志文件完整
- [ ] 可视化架构图生成

---

## 🔥 性能提升 Tips

1. **使用预训练权重**: 加载 COCO 预训练的 YOLO 权重
2. **数据增强**: Mosaic, Mixup, HSV 等
3. **更长训练**: 增加 epochs 到 150+
4. **更大的模型**: yolo11m 或 yolo11l
5. **更精细的 NAS**: 增加 steps 和 multiplier

---

## 📝 引用

```bibtex
@article{yin2021bm,
  title={BM-NAS: Bilevel Multimodal Neural Architecture Search},
  author={Yin, Yihang and Huang, Siyu and Zhang, Xiang},
  journal={arXiv preprint arXiv:2104.09379},
  year={2021}
}
```

---

**💪 Happy Coding! 有问题随时查阅文档！**
