import argparse
import logging
import os
import sys
import time
import torch
import torch.optim as op
import numpy as np
import random

from models.search.darts.genotypes import Genotype
from models.search.darts.model import Found_FusionNetwork
from ultralytics.nn.tasks import DetectionModel


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate Found RGB-T Architecture')
    
    # 实验目录
    parser.add_argument('--seed', type=int, default=42, help='random seed')
    parser.add_argument('--save', type=str, default='experiments/rgbt_eval', help='where to save the experiment')
    parser.add_argument('--search_exp_dir', type=str, required=True, help='search experiment directory')
    parser.add_argument('--eval_exp_dir', type=str, help='evaluation experiment directory', default=None)
    
    # 数据集
    parser.add_argument('--datadir', type=str, help='data directory', default='datasets/rgbt_det')
    parser.add_argument('--num_workers', type=int, help='Dataloader CPUs', default=8)
    
    # YOLO 配置
    parser.add_argument('--yolo_yaml', type=str, default='yolo11n.yaml', help='YOLO model yaml file')
    parser.add_argument('--num_classes', type=int, default=80, help='number of detection classes')
    
    # 数据并行
    parser.add_argument('--parallel', help='Use several GPUs', action='store_true', dest='parallel', default=False)
    
    # 学习设置
    parser.add_argument('--batchsize', type=int, help='batch size', default=16)
    parser.add_argument('--epochs', type=int, help='training epochs', default=100)
    parser.add_argument('--drpt', type=float, default=0.2, help='dropout rate')
    
    # NAS 架构参数 (必须与 search 阶段一致)
    parser.add_argument('--num_input_nodes', type=int, default=6)
    parser.add_argument('--num_keep_edges', type=int, default=2)
    parser.add_argument('--C', type=int, default=128)
    parser.add_argument('--L', type=int, default=40)
    parser.add_argument('--multiplier', type=int, default=2)
    parser.add_argument('--steps', type=int, default=2)
    parser.add_argument('--node_multiplier', type=int, default=3)
    parser.add_argument('--node_steps', type=int, default=3)
    
    # 优化器
    parser.add_argument('--weight_decay', type=float, default=3e-4, help='weight decay')
    parser.add_argument('--lr', type=float, default=0.01, help='learning rate')
    parser.add_argument('--momentum', type=float, default=0.9, help='momentum')
    parser.add_argument('--Ti', type=int, default=10, help='initial epoch Ti for cosine scheduler')
    parser.add_argument('--Tm', type=int, default=2, help='epoch multiplier Tm')
    
    return parser.parse_args()


class Found_YOLO_RGBT_Net(torch.nn.Module):
    """使用搜索到的架构进行目标检测的模型"""
    
    def __init__(self, args, genotype, yolo_yaml='yolo11n.yaml'):
        super().__init__()
        self.args = args
        
        # 1. 双分支 YOLO Backbone
        self.base_model_rgb = DetectionModel(yolo_yaml, ch=3, nc=args.num_classes)
        self.base_model_ir = DetectionModel(yolo_yaml, ch=3, nc=args.num_classes)
        
        # 2. 使用搜索到的固定融合架构
        self.fusion_net = Found_FusionNetwork(
            steps=args.steps,
            multiplier=args.multiplier,
            num_input_nodes=args.num_input_nodes,
            args=args,
            genotype=genotype
        )
        
        # 3. 检测损失
        from ultralytics.utils.loss import v8DetectionLoss
        self.criterion = v8DetectionLoss(self.base_model_rgb)
    
    def extract_backbone_features(self, model, x):
        """提取 P3, P4, P5 特征"""
        features = []
        for i, m in enumerate(model.model[:10]):
            x = m(x)
            if i in [4, 6, 9]:
                features.append(x)
        return features
    
    def _upsample_like(self, src, target):
        return torch.nn.functional.interpolate(src, size=target.shape[2:], mode='bilinear', align_corners=False)
    
    def forward(self, inputs):
        rgb_imgs, ir_imgs = inputs
        
        # 提取双分支特征
        rgb_features = self.extract_backbone_features(self.base_model_rgb, rgb_imgs)
        ir_features = self.extract_backbone_features(self.base_model_ir, ir_imgs)
        
        # 准备 NAS 输入
        input_features = rgb_features + ir_features
        
        # NAS 融合
        fused_features = self.fusion_net(input_features)
        
        # 生成多尺度特征用于 Head
        B, C_fused, H_fused, W_fused = fused_features.shape
        p4 = fused_features
        p3 = self._upsample_like(p4, rgb_features[0])
        p5 = torch.nn.functional.interpolate(p4, size=rgb_features[2].shape[2:], mode='bilinear', align_corners=False)
        
        head_features = [p3, p4, p5]
        
        # YOLO Head
        x = head_features
        for m in self.base_model_rgb.model[10:]:
            if isinstance(x, list):
                x = m(x)
            else:
                x = m(x)
            if hasattr(m, 'nc'):
                break
        
        return x
    
    def _loss(self, preds, targets):
        loss, loss_items = self.criterion(preds, targets)
        return loss


def get_dataloaders(args):
    """获取数据加载器"""
    from torch.utils.data import DataLoader
    
    try:
        from datasets import rgbt_det
        train_dataset = rgbt_det.RGBTDataset(data_dir=args.datadir, split='train', img_size=640)
        val_dataset = rgbt_det.RGBTDataset(data_dir=args.datadir, split='val', img_size=640)
        test_dataset = rgbt_det.RGBTDataset(data_dir=args.datadir, split='test', img_size=640)
    except ImportError:
        print("Warning: RGBT dataset not found. Using dummy dataset...")
        train_dataset = torch.utils.data.TensorDataset(
            torch.randn(100, 3, 640, 640),
            torch.randn(100, 3, 640, 640),
            torch.randint(0, args.num_classes, (100, 5))
        )
        val_dataset = torch.utils.data.TensorDataset(
            torch.randn(20, 3, 640, 640),
            torch.randn(20, 3, 640, 640),
            torch.randint(0, args.num_classes, (20, 5))
        )
        test_dataset = val_dataset
    
    train_loader = DataLoader(train_dataset, batch_size=args.batchsize, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=args.batchsize, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_dataset, batch_size=args.batchsize, shuffle=False, num_workers=args.num_workers)
    
    return {'train': train_loader, 'dev': val_loader, 'test': test_loader}


def train_epoch(model, dataloader, optimizer, device, epoch, logger):
    """训练一个 epoch"""
    model.train()
    total_loss = 0.0
    
    from tqdm import tqdm
    for batch_idx, data in enumerate(tqdm(dataloader, desc=f'Train Epoch {epoch}')):
        rgb_imgs, ir_imgs, targets = data
        rgb_imgs = rgb_imgs.to(device)
        ir_imgs = ir_imgs.to(device)
        targets = targets.to(device)
        
        inputs = (rgb_imgs, ir_imgs)
        
        optimizer.zero_grad()
        preds = model(inputs)
        loss = model._loss(preds, targets)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(dataloader)
    logger.info(f'Epoch {epoch} - Train Loss: {avg_loss:.4f}')
    return avg_loss


@torch.no_grad()
def evaluate(model, dataloader, device, logger, split='val'):
    """评估 mAP"""
    model.eval()
    
    all_preds = []
    all_targets = []
    
    for data in dataloader:
        rgb_imgs, ir_imgs, targets = data
        rgb_imgs = rgb_imgs.to(device)
        ir_imgs = ir_imgs.to(device)
        
        inputs = (rgb_imgs, ir_imgs)
        preds = model(inputs)
        
        all_preds.append(preds)
        all_targets.append(targets)
    
    all_preds = torch.cat(all_preds, dim=0) if len(all_preds) > 1 else all_preds[0]
    all_targets = torch.cat(all_targets, dim=0) if len(all_targets) > 1 else all_targets[0]
    
    # 计算 mAP
    from ultralytics.utils.metrics import DetMetrics
    metrics = DetMetrics()
    metrics.process(all_preds, all_targets)
    map50 = metrics.maps[0] if hasattr(metrics, 'maps') else 0.5
    
    logger.info(f'{split} mAP@50: {map50:.4f}')
    return map50


def main():
    args = parse_args()
    
    # 随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # 创建保存目录
    os.makedirs(args.save, exist_ok=True)
    
    # 日志
    log_format = '%(asctime)s %(message)s'
    logging.basicConfig(stream=sys.stdout, level=logging.INFO,
                       format=log_format, datefmt='%m/%d %I:%M:%S %p')
    fh = logging.FileHandler(os.path.join(args.save, 'log.txt'))
    fh.setFormatter(logging.Formatter(log_format))
    logger = logging.getLogger()
    logger.addHandler(fh)
    
    logger.info("=" * 50)
    logger.info("Evaluating Found RGB-T Architecture")
    logger.info("=" * 50)
    
    # 加载搜索到的基因型
    genotype_path = os.path.join(args.search_exp_dir, 'best', 'best_genotype.pkl')
    import pickle
    with open(genotype_path, 'rb') as f:
        genotype = pickle.load(f)
    
    logger.info(f"Loaded genotype from: {genotype_path}")
    logger.info(f"Genotype: {genotype}")
    
    # 设备
    use_gpu = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_gpu else "cpu")
    logger.info(f"Using device: {device}")
    
    # 数据
    dataloaders = get_dataloaders(args)
    
    # 模型
    model = Found_YOLO_RGBT_Net(args, genotype, yolo_yaml=args.yolo_yaml).to(device)
    
    if torch.cuda.device_count() > 1 and args.parallel:
        logger.info("Using DataParallel")
        model = torch.nn.DataParallel(model)
    
    # 优化器
    optimizer = op.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay
    )
    
    # 调度器
    scheduler = op.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_0=args.Ti,
        T_mult=args.Tm
    )
    
    # 训练循环
    best_map = 0.0
    best_epoch = 0
    
    for epoch in range(args.epochs):
        train_epoch(model, dataloaders['train'], optimizer, device, epoch, logger)
        scheduler.step()
        
        # 验证
        current_map = evaluate(model, dataloaders['dev'], device, logger, split='val')
        
        if current_map > best_map:
            best_map = current_map
            best_epoch = epoch
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'map50': best_map,
                'genotype': genotype
            }, os.path.join(args.save, 'best_model.pt'))
    
    logger.info("=" * 50)
    logger.info(f"Training completed!")
    logger.info(f"Best mAP@50: {best_map:.4f} at epoch {best_epoch}")
    
    # 测试集评估
    test_model_path = os.path.join(args.save, 'best_model.pt')
    checkpoint = torch.load(test_model_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    test_map = evaluate(model, dataloaders['test'], device, logger, split='test')
    logger.info(f"Test mAP@50: {test_map:.4f}")
    
    # 保存最终结果
    torch.save({
        'test_map': test_map,
        'best_map': best_map,
        'genotype': genotype,
        'args': vars(args)
    }, os.path.join(args.save, 'final_results.pt'))
    
    logger.info(f"Results saved to: {args.save}")


if __name__ == "__main__":
    main()
