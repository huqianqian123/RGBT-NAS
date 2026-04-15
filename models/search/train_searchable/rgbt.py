import torch
import os
import copy
from tqdm import tqdm
from models.search.darts.utils import count_parameters, save, save_pickle
import models.auxiliary.scheduler as sc
import os

from models.search.darts.utils import save, save_pickle


def train_yolo_nas(model, architect, optimizer, scheduler, dataloaders,
                   device, num_epochs=50, logger=None, plotter=None, args=None, status='search'):
    best_genotype = None
    best_map50 = 0.0
    best_epoch = 0

    best_test_genotype = None
    best_test_acc = 0
    best_test_epoch = 0
    for epoch in range(num_epochs):
        logger.info("Epoch: {}/{}".format(epoch, num_epochs))
        if hasattr(args, 'save'):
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
            all_preds = []
            all_targets = []

            for param_group in optimizer.param_groups:
                logger.info("Learning Rate: {}".format(param_group['lr']))
                break

            with tqdm(dataloaders[phase]) as t:
                # Iterate over data.
                for data in dataloaders[phase]:
                    rgb_imgs = data['img'].to(device)
                    ir_imgs = data['ir_img'].to(device)
                    inputs = (rgb_imgs, ir_imgs)

                    # updates darts cell - 架构参数更新
                    if status == 'search' and (phase == 'dev' or phase == 'test'):
                        if architect is not None:
                            begin_epoch = getattr(args, 'begin_search_epoch', 0)
                            if epoch >= begin_epoch:
                                model.train()
                                
                                # 使用当前的 inputs 和 data 计算架构梯度
                                with torch.set_grad_enabled(True):
                                    arch_preds = model(inputs)
                                    arch_loss, arch_loss_items = model.criterion(arch_preds, data)
                                    arch_loss = arch_loss.sum()
                                    
                                    # 更新架构参数
                                    architect.optimizer.zero_grad()
                                    arch_loss.backward()
                                    architect.optimizer.step()

                    # zero the parameter gradients
                    optimizer.zero_grad()

                    # forward
                    # track history if only in train
                    with torch.set_grad_enabled(phase == 'train' or (phase == 'dev' and status == 'eval')):
                        preds = model(inputs)
                        loss, loss_items = model.criterion(preds, data)
                        loss = loss.sum()
                        if phase == 'train' or (phase == 'dev' and status == 'eval'):
                            if isinstance(scheduler, sc.LRCosineAnnealingScheduler):
                                scheduler.step()
                                scheduler.update_optimizer(optimizer)
                                # 对多任务损失求和得到标量

                            loss.backward()
                            optimizer.step()


                    running_loss += loss.item()
                    t.set_postfix_str("batch_loss: {:.4f}".format(loss.item()))
                    t.update()
                        #
                        # else:
                        #     # 对应 dev 或 test 阶段，执行YOLO模型评估时需要用到eval模式获取bboxes
                        #     model.eval()
                        #     preds = model(inputs)
                        #
                        #     # 收集预测结果用于计算mAP
                        #     all_preds.append(preds)
                        #
                        #     # 重建 targets 张量用于评估[batch_idx, cls, x, y, w, h]
                        #     batch_idx = batch_on_device['batch_idx'].view(-1, 1).float()
                        #     cls = batch_on_device['cls'].float()
                        #     bboxes = batch_on_device['bboxes']
                        #     targets = torch.cat([batch_idx, cls, bboxes], dim=1)
                        #     all_targets.append(targets)

                    # 每步清理缓存，避免显存溢出
                    if device.type == 'cuda':
                        torch.cuda.empty_cache()

            # End of Phase - Statistics
            if phase == 'train':
                epoch_loss = running_loss / len(dataloaders[phase])
                logger.info('{} Loss: {:.4f}'.format(phase, epoch_loss))
            # elif phase == 'dev' or phase == 'test':
            from ultralytics.utils.metrics import DetMetrics

            # 合并所有批次的数据并计算 mAP
            if len(all_preds) > 0:
                all_preds_cat = torch.cat(all_preds, dim=0) if len(all_preds) > 1 else all_preds[0]
                all_targets_cat = torch.cat(all_targets, dim=0) if len(all_targets) > 1 else all_targets[0]

                metrics = DetMetrics()
                metrics.process(all_preds_cat, all_targets_cat)
                current_map50 = metrics.maps[0] if hasattr(metrics, 'maps') else 0.5
            else:
                current_map50 = 0.0

            logger.info('{} mAP@50: {:.4f}'.format(phase, current_map50))

            # Genotype 获取与保存
            genotype = None
            parallel = hasattr(model, 'module')

            if parallel:
                genotype = model.module.genotype()
            else:
                genotype = model.genotype()

            logger.info(str(genotype))

            # deep copy the model
            if phase == 'dev' and current_map50 >= best_map50:
                best_map50 = current_map50
                best_genotype = copy.deepcopy(genotype)
                best_epoch = epoch

                best_dir = os.path.join(args.save, 'best')
                os.makedirs(best_dir, exist_ok=True)

                if parallel:
                    save(model.module, os.path.join(best_dir, 'best_model.pt'))
                else:
                    save(model, os.path.join(best_dir, 'best_model.pt'))

                save_pickle(best_genotype, os.path.join(best_dir, 'best_genotype.pkl'))

        # End of Epoch
        file_name = "epoch_{}".format(epoch)
        if hasattr(args, 'save'):
            file_name = os.path.join(args.save, "architectures", file_name)

        if plotter is not None and genotype is not None:
            # genotype 是字典格式：{'P3': Genotype对象, 'P4': 'Simple(...)', 'P5': 'Simple(...)'}
            # 绘图函数需要 Genotype 对象，所以提取 P3 的部分
            if isinstance(genotype, dict):
                p3_genotype = genotype.get('P3', None)
                if p3_genotype is not None:
                    plotter.plot(p3_genotype, file_name, task='rgbt')
                else:
                    logger.warning("Genotype is a dict but 'P3' key not found")
            else:
                # 如果 genotype 不是字典，直接传入（兼容旧代码）
                plotter.plot(genotype, file_name, task='rgbt')

        logger.info("Current best dev mAP@50: {:.4f}, at training epoch: {}".format(best_map50, best_epoch))

    return best_map50, best_genotype


def test_yolo_nas(model, dataloaders, genotype, device, logger, args):
    """
    此函数对标 ego.py 中的 test_ego_track_acc，专门用于独立的 test 流程评估。
    """
    model.eval()
    logger.info("EXP: {}".format(args.save))
    phase = 'test'

    all_preds = []
    all_targets = []

    with tqdm(dataloaders[phase]) as t:
        for data in t:
            batch_on_device = {
                'img': data['img'].to(device),
                'ir_img': data['ir_img'].to(device),
                'batch_idx': data['batch_idx'].to(device),
                'cls': data['cls'].to(device),
                'bboxes': data['bboxes'].to(device)
            }

            rgb_imgs = batch_on_device['img']
            ir_imgs = batch_on_device['ir_img']
            inputs = (rgb_imgs, ir_imgs)

            with torch.no_grad():
                preds = model(inputs)

            all_preds.append(preds)
            batch_idx = batch_on_device['batch_idx'].view(-1, 1).float()
            cls = batch_on_device['cls'].float()
            bboxes = batch_on_device['bboxes']
            targets = torch.cat([batch_idx, cls, bboxes], dim=1)
            all_targets.append(targets)

    from ultralytics.utils.metrics import DetMetrics

    if len(all_preds) > 0:
        all_preds_cat = torch.cat(all_preds, dim=0) if len(all_preds) > 1 else all_preds[0]
        all_targets_cat = torch.cat(all_targets, dim=0) if len(all_targets) > 1 else all_targets[0]

        metrics = DetMetrics()
        metrics.process(all_preds_cat, all_targets_cat)
        test_map50 = metrics.maps[0] if hasattr(metrics, 'maps') else 0.5
    else:
        test_map50 = 0.0

    logger.info(str(genotype))
    logger.info('{} mAP@50: {:.4f}'.format(phase, test_map50))
    return test_map50