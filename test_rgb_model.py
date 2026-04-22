"""
测试 rgb.pt 模型在 RGB 数据上的性能
输出: Loss 和 mAP 指标
"""
import argparse
import logging
import os
import sys
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.metrics import DetMetrics


def parse_args():
    parser = argparse.ArgumentParser(description='Test RGB model on RGB data')
    
    # 模型配置
    parser.add_argument('--model', type=str, default='rgb.pt', help='path to trained RGB model')
    parser.add_argument('--yolo_yaml', type=str, default='yolo11n.yaml', help='YOLO model yaml file')
    parser.add_argument('--num_classes', type=int, default=1, help='number of detection classes')
    
    # 数据集配置
    parser.add_argument('--datadir', type=str, default='D:/EXPR/data/LLVIP', help='data directory')
    parser.add_argument('--split', type=str, default='val', choices=['train', 'val', 'test'], help='dataset split')
    parser.add_argument('--img_size', type=int, default=640, help='image size')
    parser.add_argument('--batch_size', type=int, default=16, help='batch size')
    parser.add_argument('--num_workers', type=int, default=8, help='dataloader workers')
    
    # 设备配置
    parser.add_argument('--device', type=str, default='cuda:0', help='device (cuda:0 or cpu)')
    
    return parser.parse_args()


class RGBOnlyDataset(torch.utils.data.Dataset):
    """仅使用 RGB 图像的数据集"""
    
    def __init__(self, data_dir, split='val', img_size=640):
        from datasets.rgbt_det import RGBTDataset
        
        # 使用现有的 RGBT 数据集，但只返回 RGB 部分
        self.dataset = RGBTDataset(
            data_dir=data_dir,
            split=split,
            img_size=img_size,
            augment=False,
            cache=True
        )
        
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        # 获取 RGB 图像、IR 图像和标签
        rgb_img, ir_img, label = self.dataset[idx]
        
        # 只返回 RGB 图像和标签
        return rgb_img, label


def collate_fn(batch):
    """自定义 collate 函数，适配 YOLO 格式"""
    imgs, labels = zip(*batch)
    
    # 堆叠图像
    imgs = torch.stack(imgs, 0)
    
    # 合并标签并添加 batch_idx
    batch_idx_list = []
    cls_merged = []
    bboxes_merged = []
    
    for i, label in enumerate(labels):
        cls = label['cls']
        bboxes = label['bboxes']
        n = len(cls)
        if n > 0:
            batch_idx_list.append(torch.full((n, 1), i, dtype=torch.long))
            cls_merged.append(cls)
            bboxes_merged.append(bboxes)
    
    # 拼接所有目标的框和类别
    if len(batch_idx_list) > 0:
        batch_idx = torch.cat(batch_idx_list, 0).view(-1)
        cls = torch.cat(cls_merged, 0).view(-1, 1)
        bboxes = torch.cat(bboxes_merged, 0)
    else:
        batch_idx = torch.zeros(0, dtype=torch.long)
        cls = torch.zeros(0, 1, dtype=torch.long)
        bboxes = torch.zeros(0, 4, dtype=torch.float32)
    
    # 构建 YOLO 需要的 target 字典
    targets = {
        'batch_idx': batch_idx,
        'cls': cls,
        'bboxes': bboxes
    }
    
    return imgs, targets


@torch.no_grad()
def evaluate_model(model, dataloader, device, num_classes):
    """
    评估模型的 Loss 和 mAP
    
    Args:
        model: YOLO 检测模型
        dataloader: 数据加载器
        device: 计算设备
        num_classes: 类别数量
    
    Returns:
        avg_loss: 平均损失
        metrics_dict: 包含 mAP 等指标的字典
    """
    model.eval()
    
    # 初始化损失函数
    criterion = v8DetectionLoss(model)
    
    # 初始化指标计算器
    metrics = DetMetrics()
    
    total_loss = 0.0
    num_batches = 0
    
    print("\n开始评估...")
    for batch_idx, (imgs, targets) in enumerate(tqdm(dataloader, desc="Evaluating")):
        # 移动数据到设备
        imgs = imgs.to(device)
        
        # 将 targets 转换为字典格式并移动到设备
        targets_dict = {
            'batch_idx': targets['batch_idx'].to(device),
            'cls': targets['cls'].to(device),
            'bboxes': targets['bboxes'].to(device)
        }
        
        # 前向传播
        preds = model(imgs)
        
        # 计算损失
        loss, loss_items = criterion(preds, targets_dict)
        total_loss += loss.item()
        num_batches += 1
        
        # 收集预测结果用于 mAP 计算
        # Ultralytics 的 DetMetrics.process 需要特定的格式
        try:
            metrics.process(preds, targets_dict)
        except Exception as e:
            print(f"Warning: mAP calculation failed for batch {batch_idx}: {e}")
    
    # 计算平均损失
    avg_loss = total_loss / num_batches
    
    # 汇总指标
    try:
        metrics.finalize()
        map50 = metrics.box.map50  # mAP@50
        map50_95 = metrics.box.map  # mAP@50-95
        precision = metrics.box.mp  # 平均精度
        recall = metrics.box.mr     # 平均召回率
        
        metrics_dict = {
            'mAP@50': map50,
            'mAP@50-95': map50_95,
            'Precision': precision,
            'Recall': recall
        }
    except Exception as e:
        print(f"Warning: Failed to calculate final metrics: {e}")
        metrics_dict = {
            'mAP@50': 0.0,
            'mAP@50-95': 0.0,
            'Precision': 0.0,
            'Recall': 0.0
        }
    
    return avg_loss, metrics_dict


def main():
    args = parse_args()
    
    # 设置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger(__name__)
    
    logger.info("=" * 60)
    logger.info("Testing RGB Model on RGB Data")
    logger.info("=" * 60)
    
    # 检查设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # 加载模型
    logger.info(f"Loading model from: {args.model}")
    if not os.path.exists(args.model):
        raise FileNotFoundError(f"Model file not found: {args.model}")
    
    # 创建模型
    model = DetectionModel(args.yolo_yaml, ch=3, nc=args.num_classes)
    
    # 加载权重
    checkpoint = torch.load(args.model, map_location=device)
    
    # 处理不同的权重格式
    if isinstance(checkpoint, dict):
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        elif 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    logger.info("Model loaded successfully")
    
    # 加载数据集
    logger.info(f"Loading dataset from: {args.datadir}, split: {args.split}")
    dataset = RGBOnlyDataset(
        data_dir=args.datadir,
        split=args.split,
        img_size=args.img_size
    )
    
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    logger.info(f"Dataset size: {len(dataset)} samples")
    logger.info(f"Dataloader batches: {len(dataloader)}")
    
    # 评估模型
    avg_loss, metrics_dict = evaluate_model(
        model=model,
        dataloader=dataloader,
        device=device,
        num_classes=args.num_classes
    )
    
    # 打印结果
    logger.info("\n" + "=" * 60)
    logger.info("Evaluation Results")
    logger.info("=" * 60)
    logger.info(f"Average Loss: {avg_loss:.4f}")
    logger.info(f"mAP@50:     {metrics_dict['mAP@50']:.4f}")
    logger.info(f"mAP@50-95:  {metrics_dict['mAP@50-95']:.4f}")
    logger.info(f"Precision:  {metrics_dict['Precision']:.4f}")
    logger.info(f"Recall:     {metrics_dict['Recall']:.4f}")
    logger.info("=" * 60)
    
    # 保存结果到文件
    results_path = os.path.join(os.path.dirname(args.model), f'test_results_{args.split}.txt')
    with open(results_path, 'w') as f:
        f.write(f"Test Results - Split: {args.split}\n")
        f.write(f"Model: {args.model}\n")
        f.write(f"Dataset: {args.datadir}\n")
        f.write(f"Image Size: {args.img_size}\n")
        f.write(f"Batch Size: {args.batch_size}\n")
        f.write("-" * 40 + "\n")
        f.write(f"Average Loss: {avg_loss:.4f}\n")
        f.write(f"mAP@50:     {metrics_dict['mAP@50']:.4f}\n")
        f.write(f"mAP@50-95:  {metrics_dict['mAP@50-95']:.4f}\n")
        f.write(f"Precision:  {metrics_dict['Precision']:.4f}\n")
        f.write(f"Recall:     {metrics_dict['Recall']:.4f}\n")
    
    logger.info(f"\nResults saved to: {results_path}")


if __name__ == "__main__":
    main()
