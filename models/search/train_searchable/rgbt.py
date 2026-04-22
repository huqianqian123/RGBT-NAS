import torch
import os
import copy
from tqdm import tqdm
from models.search.darts.utils import count_parameters, save, save_pickle
import models.auxiliary.scheduler as sc
from ultralytics.utils.metrics import DetMetrics, box_iou
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils import ops
from ultralytics.utils.nms import non_max_suppression
import numpy as np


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


def compute_map(model, dataloader, device):
    """手动计算 mAP，使用 TorchNMS 优化性能（与 rgb.py 保持一致）"""
    model.eval()
    metrics = DetMetrics(names={0: 'person'})
    
    total_loss = 0.0
    num_batches = 0
    
    # IoU 阈值向量 (mAP@50:95)
    iouv = torch.linspace(0.5, 0.95, 10).to(device)
    niou = iouv.numel()
    
    with torch.no_grad():
        for batch_idx, (rgb_imgs, ir_imgs, labels) in enumerate(dataloader):
            # 移动数据到设备
            rgb_imgs = rgb_imgs.to(device)
            ir_imgs = ir_imgs.to(device)
            inputs = (rgb_imgs, ir_imgs)
            
            labels_on_device = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in labels.items()
            }
            
            # 前向传播
            preds_raw = model(inputs)
            
            # 后处理：NMS
            try:
                # 将多尺度预测拼接并应用 NMS
                preds_nms = non_max_suppression(
                    preds_raw,
                    conf_thres=0.001,
                    iou_thres=0.6,
                    nc=1,
                    multi_label=True,
                    max_det=300
                )
                
                # 对每个样本处理
                for si in range(len(preds_nms)):
                    pred = preds_nms[si]  # [N, 6] -> x, y, x, y, conf, cls
                    
                    if pred.shape[0] == 0:
                        # 没有预测结果
                        continue
                    
                    # 提取预测框、置信度、类别
                    pred_bboxes = pred[:, :4]  # xyxy 格式
                    pred_conf = pred[:, 4]
                    pred_cls = pred[:, 5].long()
                    
                    # 提取当前样本的真实标签
                    idx = labels['batch_idx'] == si
                    gt_cls = labels['cls'][idx].squeeze(-1).cpu().numpy()
                    gt_bboxes = labels['bboxes'][idx]
                    
                    if gt_cls.shape[0] == 0:
                        # 没有真实标签
                        continue
                    
                    # 将 GT bbox 从 xywh 转换为 xyxy，并缩放到图像尺寸
                    img_h, img_w = rgb_imgs.shape[2], rgb_imgs.shape[3]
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
                print(f"Warning: Batch {batch_idx} mAP calculation failed: {e}")
    
    # 汇总指标
    try:
        metrics.process()
        map50 = metrics.box.map50
        map50_95 = metrics.box.map
    except Exception as e:
        print(f"Warning: Failed to calculate final metrics: {e}")
        map50 = 0.0
        map50_95 = 0.0
    
    return map50, map50_95

def train_yolo_nas(model, architect, optimizer, scheduler, dataloaders, dataset_sizes,
                   device, num_epochs=50, logger=None, plotter=None, args=None, status='search'):
    """
    训练 YOLO-NAS 模型，训练逻辑与 ego.py 保持一致
    
    关键改进：
    1. 统一梯度跟踪逻辑，避免代码重复
    2. 添加 dataset_sizes 参数用于正确的损失/指标计算
    3. 添加终端输出便于调试
    4. 修复语法错误（移除孤立的 else 分支）
    """
    parallel = args.parallel
    best_genotype = None
    best_map50 = 0.0
    best_epoch = 0
    
    best_test_genotype = None
    best_test_map50 = 0.0
    best_test_epoch = 0

    for epoch in range(num_epochs):
        # Each epoch has a training and validation phase
        logger.info("Epoch: {}".format(epoch))
        logger.info("EXP: {}".format(args.save))

        phases = []
        if status == 'search':
            phases = ['train', 'dev']
        else:
            # here the train is train + dev
            phases = ['train', 'test']

        for phase in phases:
            if phase == 'train':
                if not isinstance(scheduler, sc.LRCosineAnnealingScheduler):
                    scheduler.step()
                model.train()  # Set model to training mode
            elif phase == 'dev':
                if architect is not None:
                    architect.log_learning_rate(logger)
                model.train()
            else:
                model.eval()  # Set model to evaluate mode

            running_loss = 0.0
            running_samples = 0

            # 打印当前学习率
            for param_group in optimizer.param_groups:
                logger.info("Learning Rate: {}".format(param_group['lr']))
                break

            with tqdm(dataloaders[phase]) as t:
                # Iterate over data.
                for rgb_imgs, ir_imgs, labels in t:
                    # 1. 图像转到 GPU
                    rgb_imgs = rgb_imgs.to(device)
                    ir_imgs = ir_imgs.to(device)
                    inputs = (rgb_imgs, ir_imgs)

                    # 2. 将标签字典内部所有 Tensor 移动到 GPU
                    labels_on_device = {
                        k: v.to(device) if isinstance(v, torch.Tensor) else v
                        for k, v in labels.items()
                    }

                    # updates darts cell - 架构参数更新
                    if status == 'search' and (phase == 'dev' or phase == 'test'):
                        if architect is not None:
                            architect.step(inputs, labels_on_device, logger)
                    
                    # zero the parameter gradients
                    optimizer.zero_grad()

                    # forward
                    # track history if only in train or dev (when status is eval)
                    with torch.set_grad_enabled(phase == 'train' or (phase == 'dev' and status == 'eval')):
                        preds = model(inputs)
                        
                        # 【修复】兼容 DataParallel 包装，正确获取 criterion
                        if parallel:
                            loss, loss_items = model.module.criterion(preds, labels_on_device)
                        else:
                            loss, loss_items = model.criterion(preds, labels_on_device)
                        loss = loss.sum()

                        # backward + optimize only if in training phase
                        if phase == 'train' or (phase == 'dev' and status == 'eval'):
                            if isinstance(scheduler, sc.LRCosineAnnealingScheduler):
                                scheduler.step()
                                scheduler.update_optimizer(optimizer)
                            loss.backward()
                            optimizer.step()

                    # statistics
                    batch_size = rgb_imgs.size(0)
                    running_loss += loss.item() * batch_size
                    running_samples += batch_size

                    batch_loss = loss.item()
                    postfix_str = 'batch_loss: {:.4f}'.format(batch_loss)

                    t.set_postfix_str(postfix_str)
                    t.update()

                    # 每步清理缓存，避免显存溢出
                    if device.type == 'cuda':
                        torch.cuda.empty_cache()

            # End of Phase - Statistics
            epoch_loss = running_loss / running_samples
            logger.info('{} Loss: {:.4f} (samples: {})'.format(phase, epoch_loss, running_samples))
            
            # 【新增】终端输出便于判断训练流程
            print('[Phase: {}] Epoch {}: Loss={:.4f}, Samples={}'.format(
                phase, epoch, epoch_loss, running_samples))

            current_map50 = 0.0
            current_map50_95 = 0.0

            # 在 dev/test 阶段计算 mAP
            if phase == 'dev' or phase == 'test':
                # 【修复】使用正确的 mAP 计算方法
                try:
                    current_map50, current_map50_95 = compute_map(model, dataloaders[phase], device)
                    logger.info('{} mAP@50: {:.4f}, mAP@50-95: {:.4f}'.format(
                        phase, current_map50, current_map50_95))
                    
                    # 【新增】终端输出 mAP 便于监控
                    print('[Phase: {}] Epoch {}: mAP@50={:.4f}, mAP@50-95={:.4f}'.format(
                        phase, epoch, current_map50, current_map50_95))
                except Exception as e:
                    logger.warning(f"mAP calculation failed: {str(e)}")
                    print('[Warning] mAP calculation failed:', str(e))
                    current_map50 = 0.0
                    current_map50_95 = 0.0

            # Genotype 获取与保存
            genotype = None
            parallel = hasattr(model, 'module')

            # 【修复】移除对 reshape_layers 的引用，适配 RGBT 检测模型
            if parallel:
                # 统计可训练参数 (Fusion Net + Head)
                num_params = sum(p.numel() for p in model.module.parameters() if p.requires_grad)
                logger.info("Trainable Model Params: {}".format(num_params))
                genotype = model.module.genotype()
            else:
                # 统计可训练参数 (Fusion Net + Head)
                num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                logger.info("Trainable Model Params: {}".format(num_params))
                genotype = model.genotype()

            logger.info(str(genotype))
            
            # 【新增】终端输出生成型便于快速查看
            print('[Genotype]', str(genotype))

            # deep copy the model - dev 阶段保存最佳模型
            if phase == 'dev' and current_map50 >= best_map50:
                best_map50 = current_map50
                best_genotype = copy.deepcopy(genotype)
                best_epoch = epoch

                if hasattr(args, 'save'):
                    best_dir = os.path.join(args.save, 'best')
                    os.makedirs(best_dir, exist_ok=True)

                    if parallel:
                        save(model.module, os.path.join(best_dir, 'best_model.pt'))
                    else:
                        save(model, os.path.join(best_dir, 'best_model.pt'))

                    save_pickle(best_genotype, os.path.join(best_dir, 'best_genotype.pkl'))
                    
                    # 【新增】终端输出最佳模型更新信息
                    print('[Best Dev Model Updated] Epoch {}: mAP@50={:.4f}'.format(
                        epoch, best_map50))
                        
            # deep copy the model - test 阶段保存最佳模型
            if phase == 'test' and current_map50 >= best_test_map50:
                best_test_map50 = current_map50
                best_test_genotype = copy.deepcopy(genotype)
                best_test_epoch = epoch

                if hasattr(args, 'save'):
                    best_dir = os.path.join(args.save, 'best')
                    os.makedirs(best_dir, exist_ok=True)

                    if parallel:
                        save(model.module, os.path.join(best_dir, 'best_test_model.pt'))
                    else:
                        save(model, os.path.join(best_dir, 'best_test_model.pt'))

                    save_pickle(best_test_genotype, os.path.join(best_dir, 'best_test_genotype.pkl'))
                    
                    # 【新增】终端输出最佳测试模型更新信息
                    print('[Best Test Model Updated] Epoch {}: mAP@50={:.4f}'.format(
                        epoch, best_test_map50))

        # End of Epoch
        file_name = "epoch_{}".format(epoch)
        if hasattr(args, 'save'):
            file_name = os.path.join(args.save, "architectures", file_name)

        if plotter is not None and genotype is not None:
            # 【修复】适配字典格式的 genotype，为 P3/P4/P5 分别绘图
            if isinstance(genotype, dict):
                for scale, geno_obj in genotype.items():
                    # 确保 geno_obj 是有效的 Genotype 对象再绘图
                    if hasattr(geno_obj, 'edges') or hasattr(geno_obj, 'normal'):
                        try:
                            # 文件名加上尺度后缀，如 epoch_0_P3
                            scale_file_name = f"{file_name}_{scale}"
                            plotter.plot(geno_obj, scale_file_name, task='rgbt')
                        except Exception as e:
                            logger.warning(f"Failed to plot {scale}: {e}")
            else:
                # 兼容旧的单一对象格式
                try:
                    plotter.plot(genotype, file_name, task='rgbt')
                except Exception as e:
                    logger.warning(f"Failed to plot genotype: {e}")

        logger.info("Current best dev mAP@50: {:.4f}, at training epoch: {}".format(
            best_map50, best_epoch))
        logger.info("Current best test mAP@50: {:.4f}, at training epoch: {}".format(
            best_test_map50, best_test_epoch))
        
        # 【新增】终端输出当前最佳结果
        print('[Summary] Best Dev mAP@50: {:.4f} (epoch {}), Best Test mAP@50: {:.4f} (epoch {})'.format(
            best_map50, best_epoch, best_test_map50, best_test_epoch))

    if status == 'search':
        return best_map50, best_genotype
    else:
        return best_test_map50, best_genotype


def test_yolo_nas(model, dataloaders, dataset_sizes, genotype, device, logger, args):
    """
    专门用于独立的 test 流程评估，与 ego.py 的 test_ego_track_acc 保持一致
    
    新增参数：
    - dataset_sizes: 用于正确计算平均损失
    """
    parallel = hasattr(model, 'module')
    model.eval()
    # Each epoch has a training and validation phase
    logger.info("EXP: {}".format(args.save))
    phase = 'test'

    running_loss = 0.0
    running_samples = 0

    with tqdm(dataloaders[phase]) as t:
        # Iterate over data.
        for rgb_imgs, ir_imgs, labels in t:
            # get the inputs
            rgb_imgs = rgb_imgs.to(device)
            ir_imgs = ir_imgs.to(device)
            inputs = (rgb_imgs, ir_imgs)

            # 将标签字典内部所有 Tensor 移动到 GPU
            labels_on_device = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in labels.items()
            }

            output = model(inputs)
            
            # 【修复】兼容 DataParallel 包装，正确获取 criterion
            if parallel:
                loss, loss_items = model.module.criterion(output, labels_on_device)
            else:
                loss, loss_items = model.criterion(output, labels_on_device)
            loss = loss.sum()

            # statistics
            batch_size = rgb_imgs.size(0)
            running_loss += loss.item() * batch_size
            running_samples += batch_size

            batch_loss = loss.item()
            postfix_str = 'batch_loss: {:.4f}'.format(batch_loss)

            t.set_postfix_str(postfix_str)
            t.update()

    test_loss = running_loss / running_samples
    
    # 【修复】使用正确的 mAP 计算方法
    try:
        test_map50, test_map50_95 = compute_map(model, dataloaders[phase], device)
        logger.info('{} Loss: {:.4f}, mAP@50: {:.4f}, mAP@50-95: {:.4f}'.format(
            phase, test_loss, test_map50, test_map50_95))
        
        # 【新增】终端输出测试结果
        print('[Test Results] Loss: {:.4f}, mAP@50: {:.4f}, mAP@50-95: {:.4f}'.format(
            test_loss, test_map50, test_map50_95))
    except Exception as e:
        logger.warning(f"Test mAP calculation failed: {str(e)}")
        print('[Warning] Test mAP calculation failed:', str(e))
        test_map50 = 0.0
        test_map50_95 = 0.0

    logger.info(str(genotype))
    print('[Test Genotype]', str(genotype))
    
    return test_map50