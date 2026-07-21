import torch
import torch.nn as nn
import torch.optim as op
import os

import models.auxiliary.scheduler as sc
import models.auxiliary.aux_models as aux
import torch.nn.functional as F

from IPython import embed
import numpy as np
from ultralytics.utils import DEFAULT_CFG
from models.search.darts.model_search import FusionNetwork
from models.search.darts.model import Found_FusionNetwork
from models.search.plot_genotype import Plotter
from models.search.darts.architect import Architect
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.nn.tasks import DetectionModel
from models.search.train_searchable.rgbt import *
import copy
from ultralytics import YOLO
import torchvision.utils as vutils


class SimpleFusion(nn.Module):
    """
    简单融合模块：支持 concat 或逐元素相加
    用于 P4 和 P5 层（不进行架构搜索）
    """

    def __init__(self, in_channels, fusion_type='add'):
        """
        Args:
            in_channels: RGB 和 IR 的输入通道数（应该相同）
            fusion_type: 'add' (逐元素相加) 或 'concat' (通道拼接)
        """
        super().__init__()
        self.fusion_type = fusion_type

        if fusion_type == 'concat':
            # Concat 后通道数翻倍，需要用 1x1 卷积还原
            self.reduce_conv = nn.Sequential(
                nn.Conv2d(in_channels * 2, in_channels, 1, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=False)
            )
        elif fusion_type == 'add':
            # Add 不需要额外处理
            self.reduce_conv = nn.Identity()
        else:
            raise ValueError(f"Unknown fusion type: {fusion_type}")

    def forward(self, rgb_feat, ir_feat):
        """
        Args:
            rgb_feat: RGB 特征 (B, C, H, W)
            ir_feat: IR 特征 (B, C, H, W)

        Returns:
            fused_feat: 融合后的特征 (B, C, H, W)
        """
        if self.fusion_type == 'add':
            # 逐元素相加
            fused = rgb_feat + ir_feat
        elif self.fusion_type == 'concat':
            # 通道拼接
            fused = torch.cat([rgb_feat, ir_feat], dim=1)
        else:
            raise ValueError(f"Unknown fusion type: {self.fusion_type}")

        # 如果是 concat，需要降维
        return fused


class ScaleAwareAligner(nn.Module):
    """
    全尺度预对齐模块 (Bottleneck & Spatial Aligner)
    作用：接收 6 个不同尺寸和通道的特征，将它们统一到当前 NAS 单元所需的目标分辨率和投影通道数。
    """

    def __init__(self, in_channels_list, out_channel):
        super().__init__()
        # 为每一个输入特征创建一个独立的 1x1 卷积用于通道投影 (降维)
        self.out_channel = out_channel
        self.channel_projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, out_channel, 1, bias=False),
                nn.BatchNorm2d(out_channel),
                nn.ReLU(inplace=False)
            ) for c in in_channels_list
        ])

    def forward(self, features, target_size):
        # features 是一个包含 6 个特征的列表
        aligned_features = []
        for f, proj in zip(features, self.channel_projs):
            # 1. 通道对齐到 NAS 内部搜索通道 (C_search)
            if f.shape[1] != self.out_channel:
                f_proj = proj(f)
            else:
                f_proj = f

            # 2. 空间对齐到当前尺度目标分辨率
            if f_proj.shape[3] != target_size:
                h, w = f_proj.shape[2:]
                scale = min(target_size / h, target_size / w)
                new_h, new_w = int(h * scale), int(w * scale)
                f_proj = F.interpolate(f_proj, size=(new_h, new_w), mode='bilinear', align_corners=False)

            aligned_features.append(f_proj)

        return aligned_features  # 返回 6 个维度一模一样的张量

class CrossScaleEnhance(nn.Module):
    """ ✅ 我们之前定的：跨尺度增强，不合并，三路输出 """
    def __init__(self, C):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
        self.down = nn.MaxPool2d(2)
        self.conv = nn.Conv2d(3*C, C, kernel_size=1)

    def forward(self, f3, f4, f5):
        # 跨尺度全局特征
        g = self.conv(torch.cat([self.down(f3), f4, self.up(f5)], dim=1))
        # 增强注入，保持三路独立
        out3 = f3 + self.up(g)
        out4 = f4 + g
        out5 = f5 + self.down(g)
        return out3, out4, out5

def train_darts_model(dataloaders, args, opt, device, logger):
    dataset_sizes = {x: len(dataloaders[x]) for x in ['train', 'dev', 'test']}
    # num_batches_per_epoch = dataset_sizes['train'] / args.batchsize
    num_batches_per_epoch = dataset_sizes['train']

    # 检查是否使用DDP
    use_ddp = False
    local_rank = 0
    world_size = 1

    if torch.cuda.device_count() > 1 and args.parallel:
        # 初始化DDP环境
        import torch.distributed as dist
        from torch.nn.parallel import DistributedDataParallel as DDP

        if not dist.is_initialized():
            dist.init_process_group(backend='nccl')

        local_rank = dist.get_rank()
        world_size = dist.get_world_size()
        use_ddp = True

        # 设置当前设备
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")

        print(f"使用DDP训练，本地rank: {local_rank}, 总进程数: {world_size}")

    # model to train (先创建模型，因为 v8DetectionLoss 需要 model 参数)
    model = Searchable_RGB_IR_Net(args, opt, device)
    params = model.central_params()

    # 初始化检测损失函数 (必须在模型创建之后)
    criterion = model.criterion

    # optimizer and scheduler
    optimizer = None
    scheduler = None
    arch_optimizer = None
    architect = None

    # 只有当有参数需要优化时才创建优化器
    if params:
        optimizer = op.Adam(params, lr=args.eta_max, weight_decay=args.weight_decay)
        scheduler = sc.LRCosineAnnealingScheduler(args.eta_max, args.eta_min, args.Ti, args.Tm,
                                                  num_batches_per_epoch)
    else:
        print("没有可训练的参数，跳过优化器初始化")

    # 只有当有架构参数需要优化时才创建架构优化器
    arch_params = model.arch_parameters()
    if arch_params:
        arch_optimizer = op.Adam(arch_params,
                                 lr=args.arch_learning_rate, betas=(0.5, 0.999), weight_decay=args.arch_weight_decay)
    else:
        print("没有架构参数，跳过架构优化器初始化")

    # 确保模型在正确的设备上
    model.to(device)

    # hardware tuning
    parallel = False
    if use_ddp:
        # 使用DDP包装模型，启用未使用参数检测]

        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
        parallel = True
    else:
        # 单卡或DataParallel
        if torch.cuda.device_count() > 1 and args.parallel:
            model = torch.nn.DataParallel(model)
            parallel = True

    # 只有当 arch_optimizer 存在时才创建 Architect
    architect = None
    if arch_optimizer is not None:
        architect = Architect(model, args, criterion, arch_optimizer)

    plotter = Plotter(args)

    # TODO: 需要实现检测任务的训练函数
    # 对于检测任务，应该使用 mAP 而不是 accuracy
    best_map, best_genotype = train_yolo_nas(model, architect, optimizer,
                                             scheduler, dataloaders,
                                             dataset_sizes=dataset_sizes,
                                             device=device,
                                             num_epochs=args.epochs,
                                             parallel=args.parallel,
                                             logger=logger,
                                             plotter=plotter,
                                             args=args)
    return best_map, best_genotype


class Searchable_RGB_IR_Net(nn.Module):
    """
    用于双模态检测的可搜索网络 (优化版：先加载后截取，防负迁移)
    """

    def __init__(self, args, opt, device, yolo_yaml='yolo11n.yaml'):
        super().__init__()

        self.args = args
        self.opt = opt

        from ultralytics.nn.tasks import load_checkpoint
        import copy

        # 1. 实例化并加载完整的 RGB 模型
        rgb_full_model, _ = load_checkpoint(args.rgb_cp, device=device)
        # 2. 截取 Backbone (Layer 0-9)
        self.rgb_backbone = nn.Sequential(*list(rgb_full_model.model[:11]))

        # 3. 实例化并加载完整的 IR 模型
        ir_full_model, _ = load_checkpoint(args.ir_cp, device=device)
        # 4. 截取 Backbone (Layer 0-9)
        self.ir_backbone = nn.Sequential(*list(ir_full_model.model[:11]))

        # =========================================================
        # 👑 修复点 1：搜索阶段必须彻底冻结双塔！防 OOM 与架构坍塌
        # =========================================================
        for param in self.rgb_backbone.parameters():
            param.requires_grad = False
        for param in self.ir_backbone.parameters():
            param.requires_grad = False

        # 6. 初始化参考模型 (使用强模态 IR 作为检测头参考)
        self.ref_model = ir_full_model
        # 👑 修复点 2：不要用 DEFAULT_CFG 强行覆盖，防止类别数对不上报错
        self.ref_model.args = DEFAULT_CFG

        self.criterion = v8DetectionLoss(self.ref_model)
        self._criterion = self.criterion

        self.multiplier = args.multiplier
        self.steps = args.steps
        self.num_keep_edges = args.num_keep_edges

        # 7. 获取通道数并初始化 NAS 模块
        c_p3, c_p4, c_p5 = self._get_yolo_channels(self.rgb_backbone)

        all_in_channels = [c_p3, c_p4, c_p5, c_p3, c_p4, c_p5]
        c_p3_search = c_p3
        c_p4_search = c_p4
        c_p5_search = c_p5

        self.fusion_net_p3 = FusionNetwork(steps=self.steps, multiplier=self.multiplier,
                                           num_input_nodes=2, num_keep_edges=self.num_keep_edges,
                                           args=self._update_args_c(args, c_p3_search))

        self.fusion_net_p4 = FusionNetwork(steps=self.steps, multiplier=self.multiplier,
                                           num_input_nodes=2, num_keep_edges=self.num_keep_edges,
                                           args=self._update_args_c(args, c_p4_search))

        self.fusion_net_p5 = FusionNetwork(steps=self.steps, multiplier=self.multiplier,
                                           num_input_nodes=2, num_keep_edges=self.num_keep_edges,
                                           args=self._update_args_c(args, c_p5_search))

        # self.enhance = CrossScaleEnhance(self.args.C)

    def _get_yolo_channels(self, backbone):
        p3_c = backbone[4].cv2.conv.out_channels
        p4_c = backbone[6].cv2.conv.out_channels
        p5_c = backbone[10].cv2.conv.out_channels
        return p3_c, p4_c, p5_c

    def _update_args_c(self, args, c):
        import copy
        new_args = copy.deepcopy(args)
        new_args.C = c
        return new_args

    def _extract_features_from_sequential(self, seq_model, x):
        features = {}
        for i, m in enumerate(seq_model):
            x = m(x)
            if i == 4: features['p3'] = x
            if i == 6: features['p4'] = x
            if i == 10: features['p5'] = x
        return features

    def forward(self, inputs, path=None):
        rgb_imgs, ir_imgs = inputs

        # 1. 双 Backbone 提取特征 (保护梯度，由于 param.requires_grad=False，这里无需额外的 no_grad)
        f_rgb = self._extract_features_from_sequential(self.rgb_backbone, rgb_imgs)
        f_ir = self._extract_features_from_sequential(self.ir_backbone, ir_imgs)

        rgb_p3, rgb_p4, rgb_p5 = f_rgb['p3'], f_rgb['p4'], f_rgb['p5']
        ir_p3, ir_p4, ir_p5 = f_ir['p3'], f_ir['p4'], f_ir['p5']

        fused_p3 = self.fusion_net_p3([ir_p3,rgb_p3])
        fused_p4 = self.fusion_net_p4([ir_p4,rgb_p4])
        fused_p5 = self.fusion_net_p5([ir_p5,rgb_p5])

        # fused_p3,fused_p4,fused_p5 = self.enhance(fused_p3,fused_p4,fused_p5)
        # 3. 模拟 YOLO11 Head 路由 (使用 ref_model 的层定义)
        cache = {4: fused_p3, 6: fused_p4, 10: fused_p5}

        x = fused_p5

        # 这里的索引对应 ref_model (完整模型) 中的 Head 部分
        # x = self.ref_model.model[9](x)
        # x = self.ref_model.model[10](x)
        # cache[10] = x
        x = self.ref_model.model[11](x)
        x = self.ref_model.model[12]([x, cache[6]])
        x = self.ref_model.model[13](x)
        cache[13] = x

        x = self.ref_model.model[14](x)
        x = self.ref_model.model[15]([x, cache[4]])
        p3_out = self.ref_model.model[16](x)

        x = self.ref_model.model[17](p3_out)
        x = self.ref_model.model[18]([x, cache[13]])
        p4_out = self.ref_model.model[19](x)

        x = self.ref_model.model[20](p4_out)
        x = self.ref_model.model[21]([x, cache[10]])
        p5_out = self.ref_model.model[22](x)

        final_preds = self.ref_model.model[23]([p3_out, p4_out, p5_out])

        return final_preds

    def arch_parameters(self):
        params = []
        params += list(self.fusion_net_p3.arch_parameters())
        params += list(self.fusion_net_p4.arch_parameters())
        params += list(self.fusion_net_p5.arch_parameters())
        return params

    def central_params(self):
        model_params = []
        # 🚨 绝对不要把 rgb_backbone 和 ir_backbone 加进来，搜索阶段它们必须冻结！
        model_params += list(self.fusion_net_p3.parameters())
        model_params += list(self.fusion_net_p4.parameters())
        model_params += list(self.fusion_net_p5.parameters())
        # model_params += list(self.enhance.parameters())

        # 添加 Head 部分的参数（从 ref_model 中提取）
        for layer_idx in range(11, 24):
            model_params += list(self.ref_model.model[layer_idx].parameters())
        return model_params

    def genotype(self):
        return {
            'P3': self.fusion_net_p3.genotype(),
            'P4': self.fusion_net_p4.genotype(),
            'P5': self.fusion_net_p5.genotype()
        }

    def _loss(self, preds, labels):
        loss, loss_items = self.criterion(preds, labels)
        return loss


class Found_RGB_IR_Net(nn.Module):
    """使用搜索到的固定架构的 RGB-T 检测网络 (优化版：先加载后截取)"""

    def __init__(self, args, opt, genotypes, yolo_yaml='yolo11n.yaml'):
        super().__init__()
        self.writer = None
        self.args = args
        self.opt = opt
        self._genotypes = genotypes

        from ultralytics.nn.tasks import load_checkpoint
        device = opt.device if hasattr(opt, 'device') else ('cuda:0' if torch.cuda.is_available() else 'cpu')

        # 1. 加载并截取 RGB Backbone
        rgb_full_model, _ = load_checkpoint(args.rgb_cp, device=device)
        self.rgb_backbone = nn.Sequential(*list(rgb_full_model.model[:11]))

        # 2. 加载并截取 IR Backbone
        ir_full_model, _ = load_checkpoint(args.ir_cp, device=device)
        self.ir_backbone = nn.Sequential(*list(ir_full_model.model[:11]))
        for param in self.rgb_backbone.parameters():
            param.requires_grad = True
        for param in self.ir_backbone.parameters():
            param.requires_grad = True
        # 3. 设置参考模型 (用于 Head 路由和 Loss)
        self.ref_model, _ = load_checkpoint(args.ir_cp, device=device)
        self.ref_model.args = DEFAULT_CFG

        self.criterion = v8DetectionLoss(self.ref_model)

        self.multiplier = args.multiplier
        self.steps = args.steps

        # 4. 初始化融合模块
        c_p3, c_p4, c_p5 = self._get_yolo_channels(self.rgb_backbone)


        self.fusion_p3 = Found_FusionNetwork(steps=self.steps, multiplier=self.multiplier,
                                             num_input_nodes=2, num_keep_edges=args.num_keep_edges,
                                             args=self._update_args_c(args, c_p3), criterion=self.criterion,
                                             genotype=self._genotypes['P3'])


        self.fusion_p4 = Found_FusionNetwork(steps=self.steps, multiplier=self.multiplier,
                                             num_input_nodes=2, num_keep_edges=args.num_keep_edges,
                                             args=self._update_args_c(args, c_p4), criterion=self.criterion,
                                             genotype=self._genotypes['P4'])


        self.fusion_p5 = Found_FusionNetwork(steps=self.steps, multiplier=self.multiplier,
                                             num_input_nodes=2, num_keep_edges=args.num_keep_edges,
                                             args=self._update_args_c(args, c_p5), criterion=self.criterion,
                                             genotype=self._genotypes['P5'])

        # self.enhance = CrossScaleEnhance(args.C)

    def _get_yolo_channels(self, backbone):
        p3_c = backbone[4].cv2.conv.out_channels
        p4_c = backbone[6].cv2.conv.out_channels
        p5_c = backbone[10].cv2.conv.out_channels
        return p3_c, p4_c, p5_c

    def _update_args_c(self, args, c):
        new_args = copy.deepcopy(args)
        new_args.C = c
        return new_args

    def save_p3_stages(self, rgb_p3, ir_p3, out_p3, save_path):
        """
        保存 P3 尺度的各个阶段特征图（热力图形式）
        rgb_p3, ir_p3, aligned_rgb_p3, aligned_ir_p3, out_p3: shape (B, C, H, W)
        save_path: 保存路径
        """
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
        from torchvision.transforms import ToPILImage

        def to_heatmap(feat):
            """
            将特征图转换为热力图
            feat: (B, C, H, W) -> 返回 RGB 热力图 (3, H, W)
            """
            # 取 batch 中第一张图
            feat = feat[0]  # (C, H, W)

            # 方法1：取通道最大值（保留最显著的特征）
            feat_max = torch.max(feat, dim=0)[0]  # (H, W)

            # 归一化到 [0, 1]
            vmin, vmax = feat_max.min(), feat_max.max()
            if vmax > vmin:
                feat_norm = (feat_max - vmin) / (vmax - vmin)
            else:
                feat_norm = torch.zeros_like(feat_max)

            # 关键修复：先 detach 分离梯度，再转到 CPU 和 numpy
            feat_np = feat_norm.detach().cpu().numpy()

            # 使用 colormap 转换为 RGB (使用 JET 或 HOT 热力图)
            colormap = cm.jet  # 可选: jet, hot, plasma, viridis
            heatmap_rgb = colormap(feat_np)[:, :, :3]  # (H, W, 3)

            # 转换为 tensor (3, H, W)
            heatmap_tensor = torch.from_numpy(heatmap_rgb).permute(2, 0, 1)

            return heatmap_tensor

        # 为每个特征生成热力图
        vis_rgb = to_heatmap(rgb_p3)
        vis_ir = to_heatmap(ir_p3)
        # vis_ar = to_heatmap(aligned_rgb_p3)
        # vis_ai = to_heatmap(aligned_ir_p3)
        vis_out = to_heatmap(out_p3)

        # 水平拼接所有热力图
        grid = torch.cat([vis_rgb, vis_ir, vis_out], dim=2)  # dim=2 是宽度方向

        # 保存为图片
        vutils.save_image(grid, save_path, padding=2, normalize=False)

        # 额外保存一个带标签的版本（使用 matplotlib）
        try:
            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            titles = ['RGB', 'IR', 'Fused Output']
            features = [rgb_p3, ir_p3, out_p3]

            for idx, (ax, title, feat) in enumerate(zip(axes, titles, features)):
                # 取第一个batch，计算通道均值
                feat_vis = feat[0].mean(dim=0).cpu().numpy()

                # 归一化
                vmin, vmax = feat_vis.min(), feat_vis.max()
                if vmax > vmin:
                    feat_vis = (feat_vis - vmin) / (vmax - vmin)

                # 显示热力图
                im = ax.imshow(feat_vis, cmap='jet')
                ax.set_title(title, fontsize=12)
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            plt.tight_layout()

            # 保存带标签的版本
            labeled_path = save_path.replace('.png', '_labeled.png')
            plt.savefig(labeled_path, dpi=150, bbox_inches='tight')
            plt.close()

            print(f"[Labeled Heatmap Saved] {labeled_path}")
        except Exception as e:
            print(f"[Warning] Failed to save labeled heatmap: {e}")

    def forward(self, inputs, save_feature_path=None):
        rgb_imgs, ir_imgs = inputs

        # 1. 提取特征 (只跑 Backbone，效率最高)

        f_rgb = self._extract_features_from_sequential(self.rgb_backbone, rgb_imgs)
        f_ir = self._extract_features_from_sequential(self.ir_backbone, ir_imgs)

        rgb_p3, rgb_p4, rgb_p5 = f_rgb['p3'], f_rgb['p4'], f_rgb['p5']
        ir_p3, ir_p4, ir_p5 = f_ir['p3'], f_ir['p4'], f_ir['p5']

        fused_p3 = self.fusion_p3([ir_p3, rgb_p3])
        fused_p4 = self.fusion_p4([ir_p4, rgb_p4])
        fused_p5 = self.fusion_p5([ir_p5, rgb_p5])

        # out_p3, out_p4, out_p5 = self.enhance(fused_p3, fused_p4, fused_p5)
        # if save_feature_path is not None:
        #     # 检查是否为主进程（DDP环境下只有rank 0保存）
        #     is_main_process = True
        #     try:
        #         import torch.distributed as dist
        #         if dist.is_available() and dist.is_initialized():
        #             is_main_process = (dist.get_rank() == 0)
        #     except:
        #         pass
        #
        #     # 只有主进程才保存特征图
        #     if is_main_process:
        #         try:
        #             # Windows兼容：先标准化路径
        #             save_feature_path = os.path.normpath(save_feature_path)
        #
        #             # 分离目录和文件名
        #             dir_name = os.path.dirname(save_feature_path)
        #             base_name = os.path.basename(save_feature_path)
        #
        #             # 如果dir_name为空，说明是相对路径或只有文件名
        #             if not dir_name:
        #                 dir_name = '.'  # 使用当前目录
        #
        #             # 确保目录存在
        #             if dir_name and dir_name != '.':
        #                 os.makedirs(dir_name, exist_ok=True)
        #             elif dir_name == '.':
        #                 # 当前目录肯定存在，不需要创建
        #                 pass
        #
        #             # 确保文件路径有扩展名
        #             if not base_name.lower().endswith(('.png', '.jpg', '.jpeg')):
        #                 import time
        #                 name_p3 = 'feature_p3.png'
        #                 name_p4 = 'feature_p4.png'
        #                 name_p5 = 'feature_p5.png'
        #                 save_feature_path_p3 = os.path.join(save_feature_path, name_p3)
        #                 save_feature_path_p4 = os.path.join(save_feature_path, name_p4)
        #                 save_feature_path_p5 = os.path.join(save_feature_path, name_p5)
        #
        #             # 打印调试信息
        #             print(f"[Debug] Original path: {save_feature_path}")
        #             print(f"[Debug] Dir: {dir_name}, Base: {base_name}")
        #
        #             # 保存特征图
        #             self.save_p3_stages(f_rgb['p3'], f_ir['p3'], fused_p3, save_feature_path_p3)
        #             self.save_p3_stages(f_rgb['p4'], f_ir['p4'], fused_p4, save_feature_path_p4)
        #             self.save_p3_stages(f_rgb['p5'], f_ir['p5'], fused_p5, save_feature_path_p5)
        #             print(f"[Feature Map Saved] {save_feature_path}")
        #
        #         except Exception as e:
        #             import traceback
        #             print(f"[Warning] Failed to save feature map: {e}")
        #             traceback.print_exc()

        # 2. Head 路由
        cache = {4: fused_p3, 6: fused_p4, 10: fused_p5}
        x = fused_p5

        # 这里的索引对应 ref_model (完整模型) 中的 Head 部分
        # x = self.ref_model.model[9](x)
        # x = self.ref_model.model[10](x)
        # cache[10] = x
        x = self.ref_model.model[11](x)
        x = self.ref_model.model[12]([x, cache[6]])
        x = self.ref_model.model[13](x)
        cache[13] = x

        x = self.ref_model.model[14](x)
        x = self.ref_model.model[15]([x, cache[4]])
        p3_out = self.ref_model.model[16](x)

        x = self.ref_model.model[17](p3_out)
        x = self.ref_model.model[18]([x, cache[13]])
        p4_out = self.ref_model.model[19](x)

        x = self.ref_model.model[20](p4_out)
        x = self.ref_model.model[21]([x, cache[10]])
        p5_out = self.ref_model.model[22](x)
        
        return self.ref_model.model[23]([p3_out, p4_out, p5_out])

        # return self.ref_model(ir_imgs)
    def _extract_features_from_sequential(self, seq_model, x):
        features = {}
        for i, m in enumerate(seq_model):
            x = m(x)
            if i == 4: features['p3'] = x
            if i == 6: features['p4'] = x
            if i == 10: features['p5'] = x
        return features

    def central_params(self):
        # 【关键】这里包含了 Backbone 的参数，因为 Found 阶段我们要全量训练
        # list(self.fusion_p3.parameters()) + \
        # list(self.fusion_p4.parameters()) + \
        # list(self.fusion_p5.parameters()) + \
        params = list(self.rgb_backbone.parameters()) + \
                 list(self.ir_backbone.parameters()) + \
                  list(self.fusion_p3.parameters()) + \
                  list(self.fusion_p4.parameters()) + \
                  list(self.fusion_p5.parameters()) + \
                 list(self.ref_model.model[11:].parameters())# list(self.enhance.parameters()) + \
        return params

    def genotype(self):
        return self._genotypes

    def _loss(self, preds, labels):
        loss, loss_items = self.criterion(preds, labels)
        return loss





