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
        return self.reduce_conv(fused)
class ScaleAwareAligner(nn.Module):
    """
    全尺度预对齐模块 (Bottleneck & Spatial Aligner)
    作用：接收 6 个不同尺寸和通道的特征，将它们统一到当前 NAS 单元所需的目标分辨率和投影通道数。
    """

    def __init__(self, in_channels_list, out_channel):
        super().__init__()
        # 为每一个输入特征创建一个独立的 1x1 卷积用于通道投影 (降维)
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
            f_proj = proj(f)

            # 2. 空间对齐到当前尺度目标分辨率
            if f_proj.shape[2] != target_size:
                f_proj = F.interpolate(f_proj, size=target_size, mode='bilinear', align_corners=False)

            aligned_features.append(f_proj)

        return aligned_features  # 返回 6 个维度一模一样的张量

def train_darts_model(dataloaders, args, opt, device, logger):
    dataset_sizes = {x: len(dataloaders[x]) for x in ['train', 'dev', 'test']}
    # num_batches_per_epoch = dataset_sizes['train'] / args.batchsize
    num_batches_per_epoch = dataset_sizes['train']
    # model to train (先创建模型，因为 v8DetectionLoss 需要 model 参数)
    model = Searchable_RGB_IR_Net(args, opt,device)
    params = model.central_params()
    
    # 初始化检测损失函数 (必须在模型创建之后)
    criterion = model.criterion

    # optimizer and scheduler
    optimizer = op.Adam(params, lr=args.eta_max, weight_decay=1e-4)
    scheduler = sc.LRCosineAnnealingScheduler(args.eta_max, args.eta_min, args.Ti, args.Tm,
                                              num_batches_per_epoch)

    arch_optimizer = op.Adam(model.arch_parameters(),
                             lr=args.arch_learning_rate, betas=(0.5, 0.999), weight_decay=args.arch_weight_decay)

    # hardware tuning
    if torch.cuda.device_count() > 1 and args.parallel:
        model = torch.nn.DataParallel(model)
    model.to(device)
    architect = Architect(model, args, criterion, arch_optimizer)

    plotter = Plotter(args)

    # TODO: 需要实现检测任务的训练函数
    # 对于检测任务，应该使用 mAP 而不是 accuracy
    best_map,best_genotype = train_yolo_nas(model, architect, optimizer, scheduler, dataloaders, device,args.epochs, logger, plotter, args)
    return best_map,best_genotype



class Searchable_RGB_IR_Net(nn.Module):
    """
    用于双模态检测的可搜索网络
    策略：仅 P3 进行 NAS 搜索，P4/P5 使用简单融合（add 或 concat）
    """

    def __init__(self, args,opt,device, yolo_yaml='yolo11n.yaml', p4_p5_fusion='concat'):
        """
        Args:
            args: 配置参数
            opt: 选项
            yolo_yaml: YOLO 配置文件
            p4_p5_fusion: P4/P5 的融合方式，'add' 或 'concat'
        """
        super().__init__()

        self.args = args
        self.opt = opt
        self.p4_p5_fusion = p4_p5_fusion  # 保存融合方式
        
        # 1. 实例化两个完整的 YOLO 模型以获取其组件
        # 我们需要 base_model 来提供完整的 Head 结构和 Loss 计算
        from ultralytics.nn.tasks import load_checkpoint
        pretrained_model, _ = load_checkpoint('yolo11n.pt', device=device)
        self.base_model = DetectionModel(yolo_yaml, ch=3, nc=args.num_classes).to(device)
        self.base_model.load(pretrained_model)
        self.base_model.args = DEFAULT_CFG
        # 2. 初始化检测损失函数
        self.criterion = v8DetectionLoss(self.base_model)
        self._criterion = self.criterion

        self.multiplier = args.multiplier
        self.steps = args.steps
        self.num_keep_edges = args.num_keep_edges

        # 3. 获取 YOLO 各层输出通道
        c_p3, c_p4, c_p5 = self._get_yolo_channels()
        c_p3_search = c_p3 // self.multiplier
        c_p4_search = c_p4 // self.multiplier
        c_p5_search = c_p5 // self.multiplier
        
        self.in_channels = [c_p3, c_p4, c_p5, c_p3, c_p4, c_p5]
        
        # 4. 预对齐模块（仅 P3 需要，因为 P3 要进行 NAS 搜索）
        self.align_p3 = ScaleAwareAligner(self.in_channels, c_p3_search)
        
        # 5. P3: NAS 可搜索融合网络
        self.fusion_net_p3 = FusionNetwork(steps=self.steps, multiplier=self.multiplier,
                                           num_input_nodes=6, num_keep_edges=self.num_keep_edges,
                                           args=self._update_args_c(args, c_p3_search))

        # 6. P4/P5: 简单融合（不搜索）
        self.fusion_p4 = SimpleFusion(c_p4, fusion_type=p4_p5_fusion)
        self.fusion_p5 = SimpleFusion(c_p5, fusion_type=p4_p5_fusion)

    def _get_yolo_channels(self):
        # 提取 YOLO11n 对应层的输出通道
        p3_c = self.base_model.model[4].cv2.conv.out_channels
        p4_c = self.base_model.model[6].cv2.conv.out_channels
        p5_c = self.base_model.model[10].cv2.conv.out_channels
        return p3_c, p4_c, p5_c

    def _update_args_c(self, args, c):
        # 辅助函数：根据当前层通道数动态更新参数
        import copy
        new_args = copy.deepcopy(args)
        new_args.C = c
        return new_args

    def extract_backbone_features(self, model, x):
        """提取 YOLO Backbone 的 P3, P4, P5 特征层"""
        features = []
        for i, m in enumerate(model.model[:9]):  # 0-10 层通常是 Backbone + SPPF/C2PSA
            x = m(x)
            if i == 4: features.append(x)
            if i == 6: features.append(x)
            if i == 8: features.append(x)
        return features

    def forward(self, inputs):
        """
        前向传播：
        1. 双 Backbone 提取 RGB 和 IR 的 P3, P4, P5
        2. P3: NAS 融合；P4/P5: 简单融合 (add/concat)
        3. 融合特征送入 YOLO 原生 Head 进行跨尺度交互 (PANet)
        """
        rgb_imgs, ir_imgs = inputs

        # 1. 提取双模态 Backbone 特征
        f_rgb = self.extract_backbone_features(self.base_model, rgb_imgs)
        f_ir = self.extract_backbone_features(self.base_model, ir_imgs)
        
        # 分离各尺度特征
        rgb_p3, rgb_p4, rgb_p5 = f_rgb
        ir_p3, ir_p4, ir_p5 = f_ir

        # 2. 多尺度融合
        # P3: NAS 可搜索融合
        target_shape_p3 = rgb_p3.shape[3]
        all_features_p3 = [rgb_p3, rgb_p4, rgb_p5, ir_p3, ir_p4, ir_p5]
        fused_p3 = self.fusion_net_p3(self.align_p3(all_features_p3, target_shape_p3))
        
        # P4: 简单融合
        fused_p4 = self.fusion_p4(rgb_p4, ir_p4)
        
        # P5: 简单融合
        fused_p5 = self.fusion_p5(rgb_p5, ir_p5)

        # 3. 模拟 YOLO11 Head 路由 (11层-22层)
        cache = {4: fused_p3, 6: fused_p4, 10: fused_p5}

        x = fused_p5  # 从 P5 开始进入 Neck

        # 按照 YOLO11 YAML 的顺序手动推理 Head
        # 11: Upsample
        x = self.base_model.model[9](x)
        x = self.base_model.model[10](x)
        x = self.base_model.model[11](x)
        # 12: Concat [11, 6] -> 使用 fused_p4
        x = self.base_model.model[12]([x, cache[6]])
        # 13: C3k2
        x = self.base_model.model[13](x)
        cache[13] = x  # 记录用于后面 bottom-up concat

        # 14: Upsample
        x = self.base_model.model[14](x)
        # 15: Concat [14, 4] -> 使用 fused_p3
        x = self.base_model.model[15]([x, cache[4]])
        # 16: C3k2 -> P3_Out
        p3_out = self.base_model.model[16](x)

        # 17: Conv (downsample)
        x = self.base_model.model[17](p3_out)
        # 18: Concat [17, 13]
        x = self.base_model.model[18]([x, cache[13]])
        # 19: C3k2 -> P4_Out
        p4_out = self.base_model.model[19](x)

        # 20: Conv (downsample)
        x = self.base_model.model[20](p4_out)
        # 21: Concat [20, 10] -> 使用 fused_p5
        x = self.base_model.model[21]([x, cache[10]])
        # 22: C3k2 -> P5_Out
        p5_out = self.base_model.model[22](x)

        # 4. Detect 层 (23层)
        final_preds = self.base_model.model[23]([p3_out, p4_out, p5_out])

        return final_preds

    def _get_weights(self, net):
        # 获取 FusionNetwork 的 alphas 对应的 softmax 权重
        return F.softmax(net.alphas_edges, dim=-1)

    def genotype(self):
        # 只返回 P3 的基因型（因为只有 P3 进行了搜索）
        return self.fusion_net_p3.genotype()
            # 'P4': f'Simple({self.p4_p5_fusion})',
            # 'P5': f'Simple({self.p4_p5_fusion})'


    def arch_parameters(self):
        # 只返回 P3 融合网络的架构参数
        return self.fusion_net_p3.arch_parameters()

    def central_params(self):
        # 返回所有网络权重 (w)
        model_params = []
        model_params += list(self.base_model.parameters())
        model_params += list(self.fusion_net_p3.parameters())
        model_params += list(self.fusion_p4.parameters())
        model_params += list(self.fusion_p5.parameters())
        return model_params

    def _loss(self, preds, labels):
        # 封装 YOLO 的损失计算
        loss, loss_items = self.criterion(preds, labels)
        return loss



class Found_RGB_IR_Net(nn.Module):
    """使用搜索到的固定架构的 RGB-T 检测网络 (评估/重训练阶段)"""

    def __init__(self, args, opt, genotypes, yolo_yaml='yolo11n.yaml', p4_p5_fusion='add'):
        super().__init__()

        self.args = args
        self.opt = opt
        self.p4_p5_fusion = p4_p5_fusion
        # genotypes 现在是一个字典: {'P3': genotype_obj, 'P4': ..., 'P5': ...}
        self._genotypes = genotypes

        # 1. 实例化原生 YOLO 模型
        self.base_model = DetectionModel(yolo_yaml, ch=3, nc=args.num_classes)
        self.base_model.args = DEFAULT_CFG
        self.criterion = v8DetectionLoss(self.base_model)

        self.multiplier = args.multiplier
        self.steps = args.steps
        self.num_input_nodes = 2  # 每个尺度输入是 [RGB_Pi, IR_Pi]

        # 2. 获取 YOLO 原生通道数并实例化融合网络
        c_p3, c_p4, c_p5 = self._get_yolo_channels()
        c_p3_search = c_p3 // self.multiplier

        # P3: 固定的 NAS 融合网络
        self.align_p3 = ScaleAwareAligner([c_p3, c_p4, c_p5, c_p3, c_p4, c_p5], c_p3_search)
        self.fusion_p3 = Found_FusionNetwork(steps=self.steps, multiplier=self.multiplier,
                                             num_input_nodes=6,
                                             num_keep_edges=args.num_keep_edges,
                                             args=self._update_args_c(args, c_p3_search),
                                             genotype=self._genotypes['P3'])

        # P4/P5: 简单融合
        self.fusion_p4 = SimpleFusion(c_p4, fusion_type=p4_p5_fusion)
        self.fusion_p5 = SimpleFusion(c_p5, fusion_type=p4_p5_fusion)

        # 3. 通道还原层 (Channel Reduction) - 仅 P3 需要
        self.reduce_p3 = nn.Conv2d(c_p3 * self.multiplier, c_p3, 1,
                                   bias=False) if self.multiplier > 1 else nn.Identity()

    def _get_yolo_channels(self):
        p3_c = self.base_model.model[4].cv2.conv.out_channels
        p4_c = self.base_model.model[6].cv2.conv.out_channels
        p5_c = self.base_model.model[10].cv2.conv.out_channels
        return p3_c, p4_c, p5_c

    def _update_args_c(self, args, c):
        new_args = copy.deepcopy(args)
        new_args.C = c
        return new_args

    def extract_backbone_features(self, model, x):
        features = {}
        for i, m in enumerate(model.model[:11]):
            x = m(x)
            if i == 4: features['p3'] = x
            if i == 6: features['p4'] = x
            if i == 10: features['p5'] = x
        return features

    def forward(self, inputs):
        rgb_imgs, ir_imgs = inputs

        # 1. 双分支骨干特征提取
        f_rgb = self.extract_backbone_features(self.base_model, rgb_imgs)
        f_ir = self.extract_backbone_features(self.base_model, ir_imgs)

        # 2. 多尺度融合
        # P3: 固定 NAS 架构融合
        all_features_p3 = [f_rgb['p3'], f_rgb['p4'], f_rgb['p5'], 
                          f_ir['p3'], f_ir['p4'], f_ir['p5']]
        target_shape = f_rgb['p3'].shape[3]
        out_p3 = self.reduce_p3(self.fusion_p3(self.align_p3(all_features_p3, target_shape)))
        
        # P4/P5: 简单融合
        out_p4 = self.fusion_p4(f_rgb['p4'], f_ir['p4'])
        out_p5 = self.fusion_p5(f_rgb['p5'], f_ir['p5'])

        # 3. 模拟 YOLO11 Neck (11-22层) 的跨尺度特征交互逻辑
        cache = {4: out_p3, 6: out_p4, 10: out_p5}

        x = out_p5  # 起始于 P5

        # Top-down 路径
        x = self.base_model.model[11](x)  # Upsample
        x = self.base_model.model[12]([x, cache[6]])  # Concat with P4
        x = self.base_model.model[13](x)  # C3k2
        cache[13] = x

        x = self.base_model.model[14](x)  # Upsample
        x = self.base_model.model[15]([x, cache[4]])  # Concat with P3
        p3_out = self.base_model.model[16](x)  # 最终 P3 输出

        # Bottom-up 路径
        x = self.base_model.model[17](p3_out)  # Downsample
        x = self.base_model.model[18]([x, cache[13]])  # Concat
        p4_out = self.base_model.model[19](x)  # 最终 P4 输出

        x = self.base_model.model[20](p4_out)  # Downsample
        x = self.base_model.model[21]([x, cache[10]])  # Concat
        p5_out = self.base_model.model[22](x)  # 最终 P5 输出

        # 4. 最终检测头 (Detect 层)
        return self.base_model.model[23]([p3_out, p4_out, p5_out])

    def central_params(self):
        # 返回所有需要训练的参数 (w)
        return self.parameters()

    def genotype(self):
        return self._genotypes

    def _loss(self, preds, labels):
        loss, loss_items = self.criterion(preds, labels)
        return loss

    def arch_parameters(self):
        # 在评估/重训练阶段，架构参数已经固定，不需要返回
        return []

if __name__ == '__main__':
    from main_darts_searchable_rgbt import parse_args
    args = parse_args()
    model = Searchable_RGB_IR_Net(args)
    imgs = (torch.randn(1, 3, 224, 224), torch.randn(1, 3, 224, 224))
    print(model(imgs))