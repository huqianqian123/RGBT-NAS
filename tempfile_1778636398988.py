# #
# # """
# # 验证 mAP 计算正确性的脚本
# # 使用单模态（仅 RGB）进行测试，排除双模态融合的干扰
# # """
import torch
import os
from pathlib import Path

from torch.utils.data import DataLoader

from ultralytics import YOLO
from ultralytics.data import build_dataloader, build_yolo_dataset
from ultralytics.cfg import get_cfg, DEFAULT_CFG
from ultralytics.data.utils import check_det_dataset
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils import ops
from ultralytics.utils.metrics import ap_per_class, box_iou
import numpy as np
import torch.distributed as dist
from datasets.rgbt_det import RGBTDataset as rgbt_data
from datasets.rgbt_det import collate_fn as rgbt_collate_fn
def _print_per_class_table(results, class_names, phase='test', logger=None):
    """Print per-class and overall mAP table in YOLO format."""
    per_class = results.get('per_class', {})
    seen = results.get('seen', 0)
    nt_per_class = results.get('nt_per_class', {})
    nt_per_image = results.get('nt_per_image', {})

    header = f"{'Class':>18s} {'Images':>8s} {'Instances':>10s} {'P':>8s} {'R':>8s} {'mAP50':>8s} {'mAP50-95':>10s}"
    lines = []
    lines.append("=" * 80)
    lines.append(f"  {phase} Per-Class Results")
    lines.append("=" * 80)
    lines.append(header)
    lines.append("-" * 80)

    all_classes = sorted(per_class.keys(), key=lambda k: per_class[k].get('map50', 0), reverse=True)
    for cls_name in all_classes:
        m = per_class[cls_name]
        n_inst = nt_per_class.get(cls_name, 0)
        n_img = nt_per_image.get(cls_name, 0)
        lines.append(f"{cls_name:>18s} {n_img:>8d} {n_inst:>10d} "
                     f"{m.get('p', 0):>8.4f} {m.get('r', 0):>8.4f} "
                     f"{m.get('map50', 0):>8.4f} {m.get('map', 0):>10.4f}")

    lines.append("-" * 80)
    p_all = results.get('p', 0)
    r_all = results.get('r', 0)
    m_all = results.get('map', 0)
    m50_all = results.get('map50', 0)
    total_instances = sum(nt_per_class.values())
    lines.append(f"{'all':>18s} {seen:>8d} {total_instances:>10d} "
                 f"{p_all:>8.4f} {r_all:>8.4f} "
                 f"{m50_all:>8.4f} {m_all:>10.4f}")
    lines.append("=" * 80)

    table_str = "\n".join(lines)
    print(table_str)
    if logger is not None:
        logger.info(table_str)

def compute_map_single_modal(model, dataloader, device, num_classes=1, cfg=None,type = 0):
    """
    使用单模态（RGB）计算 mAP，验证评估逻辑是否正确
    完全对齐 Ultralytics YOLO 官方 DetectionValidator 实现
    """
    model.eval()

    # 定义 IoU 阈值
    iouv = torch.linspace(0.5, 0.95, 10, device=device)
    niou = iouv.numel()

    stats = []

    with torch.no_grad():
        if type == 0:
            for batch_idx, batch in enumerate(dataloader):
                # 获取 RGB 图像
                imgs = batch['img'].to(device)  # [B, 6, H, W] or [B, 3, H, W]
                # print(imgs.shape)
                # 【关键修复1】归一化处理 - 对齐官方 preprocess
                # if imgs.dtype == torch.uint8:
                #     imgs = imgs.float() / 255.0

                # 只使用 RGB 部分（如果是双模态则是前3通道）
                rgb_imgs = imgs[:, 3:] if imgs.shape[1] > 3 else imgs
                rgb_imgs = rgb_imgs.float() / 255.0
                # 单模态推理
                preds_raw = model(rgb_imgs)

                # 【关键修复2】NMS - 对齐官方 postprocess 参数
                preds_nms = non_max_suppression(
                    preds_raw,
                    conf_thres=0.001,
                    iou_thres=0.7,  # 【修复】使用默认的 IoU 阈值
                    nc=num_classes,
                    multi_label=True,  # 【修复】启用多标签
                    agnostic=False,  # 【修复】不使用类别无关 NMS
                    max_det=300,  # 【修复】限制最大检测数
                )

                # 获取图像尺寸信息
                img_h, img_w = rgb_imgs.shape[2], rgb_imgs.shape[3]

                # 【关键修复3】GT bbox 转换 - 完全对齐官方 _prepare_batch
                # 官方: ops.xywh2xyxy(bbox) * torch.tensor(imgsz, device=self.device)[[1, 0, 1, 0]]
                # imgsz = [H, W], [[1,0,1,0]] 后变成 [W, H, W, H]
                imgsz_tensor = torch.tensor([img_w, img_h, img_w, img_h], device=device)  # 【修复】改为 [W, H, W, H]

                for si, pred in enumerate(preds_nms):
                    idx = batch['batch_idx'] == si
                    gt_cls = batch['cls'][idx].squeeze(-1).to(device)
                    gt_bboxes = batch['bboxes'][idx].to(device)

                    # GT 转为 xyxy 格式并缩放到预测尺寸
                    if gt_bboxes.shape[0] > 0:
                        gt_bboxes = ops.xywh2xyxy(gt_bboxes) * imgsz_tensor

                    nl = len(gt_cls)
                    tcls = gt_cls.tolist()

                    if len(pred) == 0:
                        if nl > 0:
                            stats.append((np.zeros((0, niou), dtype=bool),
                                          np.array([]),
                                          np.array([]),
                                          tcls))
                        continue

                    pred_bboxes = pred[:, :4]
                    pred_conf = pred[:, 4]
                    pred_cls = pred[:, 5]

                    if nl == 0:
                        stats.append((np.zeros((len(pred), niou), dtype=bool),
                                      pred_conf.cpu().numpy(),
                                      pred_cls.cpu().numpy(),
                                      tcls))
                        continue

                    # 计算 TP - 使用官方 match_predictions 逻辑
                    tp = torch.zeros(len(pred), niou, dtype=torch.bool, device=device)

                    # 【关键修复4】完全对齐官方 match_predictions 实现
                    if nl > 0 and len(pred) > 0:
                        iou_matrix = box_iou(gt_bboxes, pred_bboxes)
                        correct_class = gt_cls.unsqueeze(1) == pred_cls
                        iou_filtered = iou_matrix * correct_class.float()  # 类别不匹配的 IoU 置零

                        # 对每个 IoU 阈值进行匹配
                        for iou_idx, threshold in enumerate(iouv.cpu().tolist()):
                            matches = torch.nonzero(iou_filtered >= threshold, as_tuple=False)

                            if matches.shape[0] > 0:
                                # 按 IoU 降序排序
                                iou_values = iou_filtered[matches[:, 0], matches[:, 1]]
                                sorted_idx = iou_values.argsort(descending=True)
                                matches = matches[sorted_idx]

                                # 【修复】使用 CPU + NumPy 避免 JIT 兼容性问题
                                matches_np = matches.cpu().numpy()

                                # 去重：每个预测只能匹配一个 GT（保留最高 IoU）
                                if matches_np.shape[0] > 1:
                                    _, unique_pred_idx = np.unique(matches_np[:, 1], return_index=True)
                                    matches_np = matches_np[unique_pred_idx]

                                    # 去重：每个 GT 只能匹配一个预测
                                    _, unique_gt_idx = np.unique(matches_np[:, 0], return_index=True)
                                    matches_np = matches_np[unique_gt_idx]

                                # 转回 GPU 并标记为 TP
                                matches_tensor = torch.from_numpy(matches_np).to(device)
                                tp[matches_tensor[:, 1], iou_idx] = True

                    stats.append((tp.cpu().numpy(), pred_conf.cpu().numpy(),
                                  pred_cls.cpu().numpy(), tcls))

        else:
            for batch_idx, batch in enumerate(dataloader):
                # 获取 RGB 图像
                # imgs = batch['img'].to(device)  # [B, 6, H, W] or [B, 3, H, W]
                # # print(imgs.shape)
                # # 【关键修复1】归一化处理 - 对齐官方 preprocess
                # # if imgs.dtype == torch.uint8:
                # #     imgs = imgs.float() / 255.0
                #
                # # 只使用 RGB 部分（如果是双模态则是前3通道）
                # rgb_imgs = imgs[:, 3:] if imgs.shape[1] > 3 else imgs
                # rgb_imgs = rgb_imgs.float() / 255.0
                rgb_imgs,ir_imgs,label = batch
                rgb_imgs = rgb_imgs.to(device)
                ir_imgs = ir_imgs.to(device)

                # 单模态推理
                preds_raw = model(rgb_imgs)

                # 【关键修复2】NMS - 对齐官方 postprocess 参数
                preds_nms = non_max_suppression(
                    preds_raw,
                    conf_thres=0.001,
                    iou_thres=0.7,  # 【修复】使用默认的 IoU 阈值
                    nc=num_classes,
                    multi_label=True,  # 【修复】启用多标签
                    agnostic=False,  # 【修复】不使用类别无关 NMS
                    max_det=300,  # 【修复】限制最大检测数
                )

                # 获取图像尺寸信息
                img_h, img_w = rgb_imgs.shape[2], rgb_imgs.shape[3]

                # 【关键修复3】GT bbox 转换 - 完全对齐官方 _prepare_batch
                # 官方: ops.xywh2xyxy(bbox) * torch.tensor(imgsz, device=self.device)[[1, 0, 1, 0]]
                # imgsz = [H, W], [[1,0,1,0]] 后变成 [W, H, W, H]
                imgsz_tensor = torch.tensor([img_w, img_h, img_w, img_h], device=device)  # 【修复】改为 [W, H, W, H]

                for si, pred in enumerate(preds_nms):
                    idx = label['batch_idx'] == si
                    gt_cls = label['cls'][idx].squeeze(-1).to(device)
                    gt_bboxes = label['bboxes'][idx].to(device)

                    # GT 转为 xyxy 格式并缩放到预测尺寸
                    if gt_bboxes.shape[0] > 0:
                        gt_bboxes = ops.xywh2xyxy(gt_bboxes) * imgsz_tensor

                    nl = len(gt_cls)
                    tcls = gt_cls.tolist()

                    if len(pred) == 0:
                        if nl > 0:
                            stats.append((np.zeros((0, niou), dtype=bool),
                                          np.array([]),
                                          np.array([]),
                                          tcls))
                        continue

                    pred_bboxes = pred[:, :4]
                    pred_conf = pred[:, 4]
                    pred_cls = pred[:, 5]

                    if nl == 0:
                        stats.append((np.zeros((len(pred), niou), dtype=bool),
                                      pred_conf.cpu().numpy(),
                                      pred_cls.cpu().numpy(),
                                      tcls))
                        continue

                    # 计算 TP - 使用官方 match_predictions 逻辑
                    tp = torch.zeros(len(pred), niou, dtype=torch.bool, device=device)

                    # 【关键修复4】完全对齐官方 match_predictions 实现
                    if nl > 0 and len(pred) > 0:
                        iou_matrix = box_iou(gt_bboxes, pred_bboxes)
                        correct_class = gt_cls.unsqueeze(1) == pred_cls
                        iou_filtered = iou_matrix * correct_class.float()  # 类别不匹配的 IoU 置零

                        # 对每个 IoU 阈值进行匹配
                        for iou_idx, threshold in enumerate(iouv.cpu().tolist()):
                            matches = torch.nonzero(iou_filtered >= threshold, as_tuple=False)

                            if matches.shape[0] > 0:
                                # 按 IoU 降序排序
                                iou_values = iou_filtered[matches[:, 0], matches[:, 1]]
                                sorted_idx = iou_values.argsort(descending=True)
                                matches = matches[sorted_idx]

                                # 【修复】使用 CPU + NumPy 避免 JIT 兼容性问题
                                matches_np = matches.cpu().numpy()

                                # 去重：每个预测只能匹配一个 GT（保留最高 IoU）
                                if matches_np.shape[0] > 1:
                                    _, unique_pred_idx = np.unique(matches_np[:, 1], return_index=True)
                                    matches_np = matches_np[unique_pred_idx]

                                    # 去重：每个 GT 只能匹配一个预测
                                    _, unique_gt_idx = np.unique(matches_np[:, 0], return_index=True)
                                    matches_np = matches_np[unique_gt_idx]

                                # 转回 GPU 并标记为 TP
                                matches_tensor = torch.from_numpy(matches_np).to(device)
                                tp[matches_tensor[:, 1], iou_idx] = True

                    stats.append((tp.cpu().numpy(), pred_conf.cpu().numpy(),
                                  pred_cls.cpu().numpy(), tcls))
    # 计算最终指标
    results = {'p': 0.0, 'r': 0.0, 'map50': 0.0, 'map': 0.0}

    if len(stats) > 0:
        tps = np.concatenate([x[0] for x in stats], axis=0)
        confs = np.concatenate([x[1] for x in stats], axis=0)
        pcls = np.concatenate([x[2] for x in stats], axis=0)
        tcls = np.array([cls for x in stats for cls in x[3]])

        if len(tps) > 0 and tps.any():
            ap_res = ap_per_class(
                tps, confs, pcls, tcls,
                plot=False,
                save_dir=None,
                names={i: str(i) for i in range(num_classes)}  # 【修复】正确的类别名称映射
            )
            p, r, ap = ap_res[2], ap_res[3], ap_res[5]

            results['p'] = float(p.mean())
            results['r'] = float(r.mean())
            results['map50'] = float(ap[:, 0].mean())
            results['map'] = float(ap.mean())

    return results
# def compute_map_single_modal(model, dataloader, device, args=None):
#     """
#     高性能版 mAP 计算函数。
#     🔑 优化：减少循环次数，使用预过滤策略，对齐 YOLOv8 官方逻辑。
#     """
#     model.eval()
#     is_ddp = dist.is_available() and dist.is_initialized()
#     rank = dist.get_rank() if is_ddp else 0
#
#     iouv = torch.linspace(0.5, 0.95, 10, device=device)
#     niou = iouv.numel()
#
#     stats = []
#
#     with torch.no_grad():
#         for batch_idx, batch in enumerate(dataloader):
#             # 🔑 适配 YOLO 数据格式（保持兼容性）
#             imgs = batch['img'].to(device)
#
#             if imgs.max() > 1.0:
#                 imgs = imgs.float() / 255.0
#
#             rgb_imgs = imgs[:, :3, :, :]
#             ir_imgs = imgs[:, 3:, :, :]
#
#             preds_raw = model(rgb_imgs)
#
#             # 🔑 简化 NMS 参数（提升速度）
#             preds_nms = non_max_suppression(
#                 preds_raw,
#                 conf_thres=0.001,
#                 iou_thres=0.7,  # 🔑 改为 0.6（与你的版本一致）
#                 nc=1
#                 # 🔑 移除 multi_label, agnostic, max_det 等额外参数
#             )
#
#             img_h, img_w = rgb_imgs.shape[2], rgb_imgs.shape[3]
#             whwh = torch.tensor([img_w, img_h, img_w, img_h], device=device)
#
#             for si, pred in enumerate(preds_nms):
#                 idx = batch['batch_idx'] == si
#                 gt_cls = batch['cls'][idx].squeeze(-1).to(device)
#                 gt_bboxes = batch['bboxes'][idx].to(device)
#
#                 if gt_bboxes.shape[0] > 0:
#                     gt_bboxes = ops.xywh2xyxy(gt_bboxes) * whwh
#
#                 nl = len(gt_cls)
#                 tcls = gt_cls.tolist()
#
#                 if len(pred) == 0:
#                     if nl > 0:
#                         stats.append((np.zeros((0, niou), dtype=bool), np.array([]), np.array([]), tcls))
#                     continue
#
#                 pred_bboxes = pred[:, :4]
#                 pred_conf = pred[:, 4]
#                 pred_cls = pred[:, 5]
#
#                 if nl == 0:
#                     stats.append((np.zeros((len(pred), niou), dtype=bool), pred_conf.cpu().numpy(),
#                                   pred_cls.cpu().numpy(), tcls))
#                     continue
#
#                 # ===== 🔑 核心优化：预过滤 + 单次匹配 =====
#                 tp = torch.zeros(len(pred), niou, dtype=torch.bool, device=device)
#
#                 # 步骤1：计算 IoU 和类别匹配
#                 iou_matrix = box_iou(gt_bboxes, pred_bboxes)
#                 correct_class = gt_cls.unsqueeze(1) == pred_cls
#
#                 # 🔑 步骤2：只保留 IoU >= 0.5 且类别正确的候选（大幅减少计算量）
#                 x = torch.where((iou_matrix >= iouv[0]) & correct_class)
#
#                 if x[0].shape[0] > 0:
#                     # 步骤3：构建匹配矩阵 [GT_idx, Pred_idx, IoU]
#                     matches = torch.cat((torch.stack(x, 1), iou_matrix[x[0], x[1]][:, None]), 1).cpu().numpy()
#
#                     if matches.shape[0] > 1:
#                         # 步骤4：按 IoU 降序排序
#                         matches = matches[matches[:, 2].argsort()[::-1]]
#                         # 步骤5：预测框去重
#                         matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
#                         # 步骤6：重新排序（因为上一步打乱了顺序）
#                         matches = matches[matches[:, 2].argsort()[::-1]]
#                         # 步骤7：GT 去重
#                         matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
#
#                     # 步骤8：转回 GPU 并判定所有 10 个 IoU 阈值
#                     matches = torch.from_numpy(matches).to(device)
#                     gt_idx, pred_idx = matches[:, 0].long(), matches[:, 1].long()
#                     match_ious = iou_matrix[gt_idx, pred_idx]
#
#                     # 🔑 关键：一次性判定所有阈值（而不是循环 10 次）
#                     tp[pred_idx] = match_ious.unsqueeze(1) >= iouv
#
#                 stats.append((tp.cpu().numpy(), pred_conf.cpu().numpy(), pred_cls.cpu().numpy(), tcls))
#
#     # ===== DDP 汇总 =====
#     if is_ddp:
#         try:
#             gathered_stats = [None] * dist.get_world_size()
#
#             # 🔑 添加 barrier 确保同步
#             dist.barrier()
#             dist.all_gather_object(gathered_stats, stats)
#             dist.barrier()
#
#             stats = [item for sublist in gathered_stats for item in sublist]
#         except Exception as e:
#             if rank == 0:
#                 print(f"[Warning] DDP gather failed: {e}, using local stats")
#             gathered_stats = [stats if i == rank else [] for i in range(dist.get_world_size())]
#
#     results = {'p': 0.0, 'r': 0.0, 'map50': 0.0, 'map': 0.0}
#
#     if rank == 0:
#         if len(stats) > 0:
#             # 🔑 安全检查：避免空数组
#             tps_list = [x[0] for x in stats if len(x[0]) > 0]
#             confs_list = [x[1] for x in stats if len(x[1]) > 0]
#             pcls_list = [x[2] for x in stats if len(x[2]) > 0]
#             tcls_list = [cls for x in stats for cls in x[3]]
#
#             if tps_list and confs_list and pcls_list:
#                 tps = np.concatenate(tps_list, axis=0)
#                 confs = np.concatenate(confs_list, axis=0)
#                 pcls = np.concatenate(pcls_list, axis=0)
#                 tcls = np.array(tcls_list)
#
#                 if len(tps) > 0 and tps.any():
#                     try:
#                         ap_res = ap_per_class(
#                             tps, confs, pcls, tcls,
#                             plot=False,
#                             save_dir=None,
#                             names={0:"person"}
#                         )
#                         p, r, ap = ap_res[2], ap_res[3], ap_res[5]
#
#                         results['p'] = float(p.mean())
#                         results['r'] = float(r.mean())
#                         results['map50'] = float(ap[:, 0].mean())
#                         results['map'] = float(ap.mean())
#                     except Exception as e:
#                         print(f"[Error] mAP calculation failed: {e}")
#
#     if is_ddp:
#         try:
#             res_tensor = torch.tensor([results['p'], results['r'], results['map50'], results['map']],
#                                       device=device, dtype=torch.float32)
#             dist.broadcast(res_tensor, src=0)
#             results['p'] = res_tensor[0].item()
#             results['r'] = res_tensor[1].item()
#             results['map50'] = res_tensor[2].item()
#             results['map'] = res_tensor[3].item()
#         except Exception as e:
#             if rank == 0:
#                 print(f"[Error] DDP broadcast failed: {e}")
#
#     return results


def main():
    print("=" * 80)
    print("验证 mAP 计算 - 单模态测试")
    print("=" * 80)

    # 配置
    yaml_path = "LLVIP.yaml"  # 修改为您的数据集 YAML
    rgb_model_path = "rgb.pt"  # 修改为您的 RGB 预训练模型
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    num_classes = 1
    batch_size = 32

    print(f"\n📊 配置信息:")
    print(f"   - 数据集: {yaml_path}")
    print(f"   - 模型: {rgb_model_path}")
    print(f"   - 设备: {device}")
    print(f"   - 类别数: {num_classes}")

    # 1. 加载数据集
    print(f"\n🔄 加载数据集...")
    data_info = check_det_dataset(yaml_path)
    test_path = data_info.get('test', data_info.get('train'))

    cfg = get_cfg(cfg=DEFAULT_CFG)
    cfg.channels = 3
    cfg.imgsz = 640
    cfg.conf = 0.001  # 【添加】置信度阈值
    cfg.iou = 0.7  # 【添加】IoU 阈值
    cfg.single_cls = False  # 【添加】单类别设置
    cfg.agnostic_nms = False  # 【添加】NMS 设置
    cfg.max_det = 300  # 【添加】最大检测数
    data_info['channels'] = 3

    dataset = build_yolo_dataset(
        cfg, test_path, batch_size, data_info,
        mode='test', rect=False, stride=32
    )

    dataloader = build_dataloader(
        dataset, batch_size, workers=4,
        shuffle=False, rank=-1
    )
    print(f"   ✅ yolo数据加载完成: {len(dataset)} 样本")
    # test_dataset = rgbt_data(
    #     data_dir="D:/EXPR/data/LLVIP",
    #     split='test',
    #     augment=False,
    #     ir_gaussian_blur=True,
    #     ir_normalize_method='minmax',
    #     cache=True
    # )
    # test_sampler = None
    # test_dataloader = DataLoader(
    #     test_dataset,
    #     batch_size=batch_size,
    #     shuffle=False,
    #     sampler=test_sampler,
    #     num_workers=4,
    #     drop_last=False,
    #     collate_fn=rgbt_collate_fn
    # )
    # print(f"   ✅ 数据集加载完成: {len(test_dataset)} 样本")

    # 2. 加载单模态 RGB 模型
    print(f"\n🔄 加载 RGB 模型...")
    model, _ = load_checkpoint("ir.pt", device=device)
    # model_1 = YOLO("D:/Experiments/RGBT(Single)/rgb.pt")
    # model_1.to(device)
    # model_1.eval()
    model.to(device)
    model.eval()
    print(f"   ✅ 模型加载完成")

    # 3. 计算 mAP
    print(f"\n🔄 计算 mAP...")
    results = compute_map_single_modal(
        model, dataloader, device, num_classes
    )
    # # results2 = compute_map_single_modal(
    # #     model_1.model, dataloader, device, num_classes, cfg
    # # )
    #
    # print(f"\n{'=' * 80}")
    # print(f"📈 单模态 RGB 模型评估结果:")
    # print(f"{'=' * 80}")
    # print(f"   Precision: {results['p']:.4f}")
    # print(f"   Recall:    {results['r']:.4f}")
    # print(f"   mAP@50:    {results['map50']:.4f}")
    # print(f"   mAP@50-95: {results['map']:.4f}")
    # print(f"{'=' * 80}")


    # print(f"\n🔄 计算 mAP...")
    # results = compute_map_single_modal(
    #     model, test_dataloader, device, num_classes, cfg, type=1
    # )    # results2 = compute_map_single_modal(
    #     model_1.model, dataloader, device, num_classes, cfg
    # )

    print(f"\n{'=' * 80}")
    print(f"📈 单模态 RGB 模型评估结果:")
    print(f"{'=' * 80}")
    print(f"   Precision: {results['p']:.4f}")
    print(f"   Recall:    {results['r']:.4f}")
    print(f"   mAP@50:    {results['map50']:.4f}")
    print(f"   mAP@50-95: {results['map']:.4f}")
    print(f"{'=' * 80}")

    # # 4. 验证合理性
    # print(f"\n🔍 结果分析:")
    # if results['map50'] < 0.1:
    #     print(f"   ⚠️  mAP@50 过低 (< 10%)，可能存在问题:")
    #     print(f"      - 检查数据归一化是否正确")
    #     print(f"      - 检查类别名称是否匹配")
    #     print(f"      - 检查模型是否正确加载")
    # elif results['map50'] < 0.3:
    #     print(f"   ⚡ mAP@50 偏低 (10%-30%)，可能需要:")
    #     print(f"      - 更多训练轮数")
    #     print(f"      - 调整学习率")
    # elif results['map50'] < 0.6:
    #     print(f"   ✅ mAP@50 合理 (30%-60%)")
    # else:
    #     print(f"   🎉 mAP@50 优秀 (> 60%)")
    #
    # # 5. 与 YOLO 官方验证对比
    # print(f"\n🔄 使用 YOLO 官方验证方法对比...")
    # try:
    #     # 创建临时验证器
    #     from ultralytics.models.yolo.detect import DetectionValidator
    #
    #     # 注意：这里需要适配双模态数据，暂时跳过
    #     print(f"   ⚠️  官方验证器需要适配双模态数据，暂不对比")
    # except Exception as e:
    #     print(f"   ⚠️  对比失败: {e}")
    #
    # print(f"\n✅ 验证完成！")


if __name__ == "__main__":
    main()
# from ultralytics import YOLO
# if __name__ == "__main__":
#     model  = YOLO("D:/Experiments/RGBT(Single)/ir.pt")
#     model.val(data="D:/Experiments/RGBT/LLVIP.yaml")

# import numpy as np
# import cv2
# from pathlib import Path
#
#
# def merge_rgb_ir(rgb_dir, ir_dir, output_dir, suffix='.npy'):
#     """
#     rgb_dir: 存放 RGB 图像的目录
#     ir_dir:  存放 IR 图像的目录
#     output_dir: 输出 6 通道数组的目录
#     """
#     output_dir = Path(output_dir)
#     output_dir.mkdir(parents=True, exist_ok=True)
#
#     rgb_paths = sorted(Path(rgb_dir).glob('*.jpg'))  # 根据实际格式调整
#     for rgb_path in rgb_paths:
#         name = rgb_path.stem
#         ir_path = Path(ir_dir) / f"{name}.jpg"
#         if not ir_path.exists():
#             print(f"Warning: {ir_path} not found")
#             continue
#
#         rgb = cv2.imread(str(rgb_path))  # [H,W,3] BGR
#         ir = cv2.imread(str(ir_path))  # [H,W,3] 灰度图也可能是3通道
#         # 若 IR 是单通道，复制成3通道（保持维度统一）
#         if ir.ndim == 2:
#             ir = cv2.merge([ir, ir, ir])
#
#         # 确保尺寸一致（按需 resize）
#         if rgb.shape[:2] != ir.shape[:2]:
#             ir = cv2.resize(ir, (rgb.shape[1], rgb.shape[0]))
#
#         merged = np.concatenate([rgb, ir], axis=-1)  # [H,W,6]
#         np.save(output_dir / f"{name}.npy", merged)
#
# if __name__ == '__main__':
#     rgb_dir = "D:/EXPR/data/LLVIP/images/test"
#     ir_dir = "D:/EXPR/data/LLVIP/image/test"
#     output_dir = "D:/EXPR/LLVIP/images/test"
#     merge_rgb_ir(rgb_dir, ir_dir, output_dir)
