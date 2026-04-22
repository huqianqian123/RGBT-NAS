import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import os
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils import DEFAULT_CFG
from ultralytics.models.yolo.detect import DetectionValidator
# ================= 配置区 =================
DATA_DIR = 'D:/EXPR/data/LLVIP'
WEIGHTS_PATH = 'rgb.pt'
IMG_SIZE = 640
BATCH_SIZE = 4
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class DebugRGBTDataset(Dataset):
    def __init__(self, data_dir, split='train'):
        self.data_dir = Path(data_dir)
        self.split = split
        self.img_dir = self.data_dir / 'visible' / self.split
        self.label_dir = self.data_dir / 'labels' / self.split

        self.im_files = []
        for img_path in sorted(self.img_dir.glob('*.jpg')):
            lbl_path = self.label_dir / f"{img_path.stem}.txt"
            if lbl_path.exists():
                self.im_files.append((str(img_path), str(lbl_path)))

        print(f"Loaded {len(self.im_files)} valid samples for debugging.")

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.im_files)

    def __getitem__(self, idx):
        img_path, lbl_path = self.im_files[idx]
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_tensor = self.transform(img)

        labels = []
        with open(lbl_path, 'r') as f:
            for line in f.readlines():
                parts = list(map(float, line.strip().split()))
                if len(parts) == 5:
                    labels.append(parts)

        labels = np.array(labels, dtype=np.float32)
        if len(labels) == 0:
            cls = torch.zeros((0, 1), dtype=torch.long)
            bboxes = torch.zeros((0, 4), dtype=torch.float32)
        else:
            cls = torch.from_numpy(labels[:, 0:1]).long()
            bboxes = torch.from_numpy(labels[:, 1:5]).float()

        return img_tensor, {'cls': cls, 'bboxes': bboxes}


def debug_collate_fn(batch):
    imgs, labels = zip(*batch)
    imgs = torch.stack(imgs, 0)
    batch_idx_list, cls_merged, bboxes_merged = [], [], []
    for i, label in enumerate(labels):
        c, b = label['cls'], label['bboxes']
        n = len(c)
        if n > 0:
            batch_idx_list.append(torch.full((n, 1), i, dtype=torch.long))
            cls_merged.append(c)
            bboxes_merged.append(b)

    batched_labels = {
        'batch_idx': torch.cat(batch_idx_list, 0).view(-1) if batch_idx_list else torch.zeros(0, dtype=torch.long),
        'cls': torch.cat(cls_merged, 0).view(-1, 1) if cls_merged else torch.zeros((0, 1), dtype=torch.long),
        'bboxes': torch.cat(bboxes_merged, 0) if bboxes_merged else torch.zeros((0, 4), dtype=torch.float32)
    }
    return imgs, batched_labels


def compute_map(model, dataloader, device, multi_label=True):
    """手动计算 mAP，使用 TorchNMS 优化性能"""
    from ultralytics.utils.metrics import DetMetrics, box_iou
    from ultralytics.utils.loss import v8DetectionLoss
    from ultralytics.utils import ops
    from ultralytics.utils.nms import non_max_suppression, TorchNMS
    import numpy as np
    
    model.eval()
    metrics = DetMetrics(names={0: 'person'})
    criterion = v8DetectionLoss(model)
    
    total_loss = 0.0
    num_batches = 0
    
    # IoU 阈值向量 (mAP@50:95)
    iouv = torch.linspace(0.5, 0.95, 10).to(device)
    niou = iouv.numel()
    
    print("\n开始评估...")
    with torch.no_grad():
        for batch_idx, (imgs, targets) in enumerate(dataloader):
            # 移动数据到设备
            imgs = imgs.to(device)
            targets_on_device = {k: v.to(device) for k, v in targets.items()}
            
            # 前向传播
            preds_raw = model(imgs)
            
            # 计算损失
            loss, loss_items = criterion(preds_raw, targets_on_device)
            total_loss += loss.sum().item()
            num_batches += 1
            
            # 后处理：NMS（使用优化的 non_max_suppression）
            try:
                preds_nms = non_max_suppression(
                    preds_raw,
                    conf_thres=0.001,
                    iou_thres=0.6,
                    nc=1,
                    multi_label=multi_label,
                    max_det=300
                )
                
                # 对每个样本处理
                for si in range(len(preds_nms)):
                    pred = preds_nms[si]  # [N, 6] -> x, y, x, y, conf, cls
                    
                    if pred.shape[0] == 0:
                        continue
                    
                    # 提取预测框、置信度、类别
                    pred_bboxes = pred[:, :4]  # xyxy 格式
                    pred_conf = pred[:, 4]
                    pred_cls = pred[:, 5].long()
                    
                    # 提取当前样本的真实标签
                    idx = targets['batch_idx'] == si
                    gt_cls = targets['cls'][idx].squeeze(-1).cpu().numpy()
                    gt_bboxes = targets['bboxes'][idx]
                    
                    if gt_cls.shape[0] == 0:
                        continue
                    
                    # 将 GT bbox 从 xywh 转换为 xyxy，并缩放到图像尺寸
                    img_h, img_w = imgs.shape[2], imgs.shape[3]
                    gt_bboxes_xyxy = ops.xywh2xyxy(gt_bboxes.cpu()) * torch.tensor([img_w, img_h, img_w, img_h])
                    
                    # 【优化】使用 vectorized IoU 计算
                    iou_matrix = box_iou(gt_bboxes_xyxy.to(device), pred_bboxes)
                    
                    # 【优化】向量化 TP 匹配
                    correct = _match_predictions_vectorized(
                        pred_cls, pred_conf, gt_cls, iou_matrix, iouv, niou, device
                    )
                    
                    # 更新统计信息
                    metrics.update_stats({
                        'tp': correct.cpu().numpy(),
                        'conf': pred_conf.cpu().numpy(),
                        'pred_cls': pred_cls.cpu().numpy(),
                        'target_cls': gt_cls,
                        'target_img': np.array([si])
                    })
                    
            except Exception as e:
                print(f"Warning: Batch {batch_idx} processing failed: {e}")
                import traceback
                traceback.print_exc()
    
    # 计算平均损失
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    
    # 汇总指标
    try:
        metrics.process()
        map50 = metrics.box.map50
        map50_95 = metrics.box.map
        precision = metrics.box.mp
        recall = metrics.box.mr
        
        print(f"Average Loss: {avg_loss:.4f}")
        print(f"Precision:  {precision:.4f}")
        print(f"Recall:     {recall:.4f}")
        print(f"mAP@50:     {map50:.4f}")
        print(f"mAP@50-95:  {map50_95:.4f}")
    except Exception as e:
        print(f"Warning: Failed to calculate final metrics: {e}")
        import traceback
        traceback.print_exc()
        map50 = 0.0
        map50_95 = 0.0
    
    return map50, map50_95


def _match_predictions_vectorized(pred_cls, pred_conf, gt_cls, iou_matrix, iouv, niou, device):
    """
    向量化的预测-真实框匹配函数，比循环版本更高效
    
    Args:
        pred_cls: 预测类别 [N_pred]
        pred_conf: 预测置信度 [N_pred]
        gt_cls: 真实类别 [N_gt]
        iou_matrix: IoU 矩阵 [N_gt, N_pred]
        iouv: IoU 阈值向量
        niou: IoU 阈值数量
        device: 计算设备
    
    Returns:
        correct: 匹配结果 [N_pred, niou]
    """
    n_pred = pred_cls.shape[0]
    n_gt = gt_cls.shape[0]
    
    correct = torch.zeros((n_pred, niou), dtype=torch.bool, device=device)
    
    # 对每个真实框
    for gi in range(n_gt):
        gt_class = gt_cls[gi]
        
        # 找到相同类别的预测
        cls_mask = (pred_cls == gt_class)
        if not cls_mask.any():
            continue
        
        # 获取该类别的预测索引
        pred_indices = torch.nonzero(cls_mask, as_tuple=False).squeeze(1)
        
        # 获取对应的 IoU 值
        gt_ious = iou_matrix[gi, pred_indices]  # [N_matched_preds]
        
        # 按置信度降序排序
        matched_confs = pred_conf[pred_indices]
        sorted_order = torch.argsort(matched_confs, descending=True)
        
        sorted_ious = gt_ious[sorted_order]
        sorted_pred_idx = pred_indices[sorted_order]
        
        # 对每个 IoU 阈值进行匹配
        for diou in range(niou):
            threshold = iouv[diou]
            
            # 找到第一个超过阈值的预测（已经是按置信度排序的）
            above_threshold = sorted_ious >= threshold
            
            if above_threshold.any():
                # 取第一个（置信度最高的）
                best_idx = torch.argmax(above_threshold.int()).item()
                correct[sorted_pred_idx[best_idx], diou] = True
    
    return correct

def main():
    print(f"Using device: {DEVICE}")
    dataset = DebugRGBTDataset(DATA_DIR, split='train')
    # 增加一个验证集，用于测试 mAP
    val_dataset = DebugRGBTDataset(DATA_DIR, split='test')
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=debug_collate_fn, num_workers=0)
    val_dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=debug_collate_fn, num_workers=0)

    model = YOLO(WEIGHTS_PATH).model.to(DEVICE)
    model.args = DEFAULT_CFG
    model.train()

    for param in model.parameters():
        param.requires_grad = True

    criterion = v8DetectionLoss(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # 训练循环
    for batch_idx, (imgs, labels) in enumerate(dataloader):
        imgs = imgs.to(DEVICE)
        labels_on_device = {k: v.to(DEVICE) for k, v in labels.items()}

        optimizer.zero_grad()
        preds = model(imgs)
        loss, loss_items = criterion(preds, labels_on_device)
        total_loss = loss.sum()
        total_loss.backward()
        optimizer.step()

        print(f"Batch [{batch_idx + 1}] Loss: {total_loss.item():.4f}")

        # 每 50 个 batch 计算一次 mAP
        if (batch_idx + 1) % 20 == 0:
            print("\nCalculating mAP...")
            map50, map50_95 = compute_map(model, val_dataloader, DEVICE)
            print(f"mAP@50: {map50:.4f}, mAP@50-95: {map50_95:.4f}\n")
            model.train()  # 记得切回训练模式


if __name__ == '__main__':
    main()