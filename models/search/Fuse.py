"""
NAS融合模块 - YOLO兼容版本
基于DARTS搜索得到的genotype构建可配置的融合模块
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict


class SpatialAttentionModule(nn.Module):
    """空间注意力模块"""
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attn = self.conv(torch.cat([avg_out, max_out], dim=1))
        return x * attn


class ChannelAttentionModule(nn.Module):
    """通道注意力模块"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class NASFusionCell(nn.Module):
    """NAS融合单元，根据genotype配置构建"""

    def __init__(self, in_channels, genotype=None):
        """
        Args:
            in_channels: 输入通道数（每个输入的通道数）
            genotype: DARTS搜索得到的genotype结构
        """
        super().__init__()
        self.in_channels = in_channels
        self.genotype = genotype

        # 默认操作映射
        self.op_map = {
            'skip': lambda c: nn.Identity(),
            'conv_1x1': lambda c: nn.Sequential(
                nn.Conv2d(c, c, 1, bias=False),
                nn.BatchNorm2d(c),
                nn.ReLU(inplace=True)
            ),
            'conv_3x3': lambda c: nn.Sequential(
                nn.Conv2d(c, c, 3, padding=1, bias=False),
                nn.BatchNorm2d(c),
                nn.ReLU(inplace=True)
            ),
            'spatial_attn': lambda c: SpatialAttentionModule(c),
            'channel_attn': lambda c: ChannelAttentionModule(c),
            'none': lambda c: ZeroModule()
        }

        # 如果没有提供genotype，使用默认融合策略
        if genotype is None:
            self.fusion_ops = self._build_default_fusion()
        else:
            self.fusion_ops = self._build_from_genotype()

    def _build_default_fusion(self):
        """构建默认融合策略"""
        # 简单的concat + conv融合
        fusion = nn.Sequential(
            nn.Conv2d(self.in_channels * 2, self.in_channels, 1, bias=False),
            nn.BatchNorm2d(self.in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.in_channels, self.in_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.in_channels),
            nn.ReLU(inplace=True)
        )
        return fusion

    def _build_from_genotype(self):
        """根据genotype构建融合网络"""
        # 这里可以根据实际的genotype结构来构建更复杂的融合网络
        # 暂时返回默认融合策略
        return self._build_default_fusion()

    def forward(self, rgb_feat, ir_feat):
        """
        Args:
            rgb_feat: RGB特征 (B, C, H, W)
            ir_feat: IR特征 (B, C, H, W)
        Returns:
            fused: 融合特征 (B, C, H, W)
        """
        combined = torch.cat([rgb_feat, ir_feat], dim=1)
        return self.fusion_ops(combined)


class ZeroModule(nn.Module):
    """零模块，用于占位"""
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x.mul(0.)


class NAS_Fuse(nn.Module):
    """
    NAS融合模块 - YOLO兼容版本
    接收6个特征（RGB和IR的P3/P4/P5）及Genotype，输出融合后的3个特征
    """

    def __init__(self, in_channels_list=None, out_channels_list=None, genotype=None, **kwargs):
        """
        Args:
            in_channels_list: 输入通道列表 [c_p3_rgb, c_p4_rgb, c_p5_rgb, c_p3_ir, c_p4_ir, c_p5_ir]
            out_channels_list: 输出通道列表 [c_p3_out, c_p4_out, c_p5_out]
            genotype: DARTS搜索得到的genotype结构，可以是单个或字典{'P3': ..., 'P4': ..., 'P5': ...}
            **kwargs: 其他参数
        """
        super().__init__()

        # 默认通道配置（YOLO11n的典型配置）
        if in_channels_list is None:
            in_channels_list = [256, 512, 1024, 256, 512, 1024]  # P3,P4,P5 for RGB and IR
        if out_channels_list is None:
            out_channels_list = [256, 512, 1024]  # P3,P4,P5 output

        self.in_channels_list = in_channels_list
        self.out_channels_list = out_channels_list
        self.genotype = genotype

        # 解析genotype
        if isinstance(genotype, dict):
            self.genotype_p3 = genotype.get('P3', None)
            self.genotype_p4 = genotype.get('P4', None)
            self.genotype_p5 = genotype.get('P5', None)
        else:
            # 如果只有一个genotype，所有尺度共用
            self.genotype_p3 = genotype
            self.genotype_p4 = genotype
            self.genotype_p5 = genotype

        # 创建各尺度的融合模块
        self.fuse_p3 = NASFusionCell(in_channels_list[0], self.genotype_p3)  # RGB P3
        self.fuse_p4 = NASFusionCell(in_channels_list[1], self.genotype_p4)  # RGB P4
        self.fuse_p5 = NASFusionCell(in_channels_list[2], self.genotype_p5)  # RGB P5

        # 对齐层：确保IR特征与RGB特征通道数一致
        self.align_ir_p3 = nn.Conv2d(in_channels_list[3], in_channels_list[0], 1) if in_channels_list[3] != in_channels_list[0] else nn.Identity()
        self.align_ir_p4 = nn.Conv2d(in_channels_list[4], in_channels_list[1], 1) if in_channels_list[4] != in_channels_list[1] else nn.Identity()
        self.align_ir_p5 = nn.Conv2d(in_channels_list[5], in_channels_list[2], 1) if in_channels_list[5] != in_channels_list[2] else nn.Identity()

        # 输出调整层
        self.out_adjust_p3 = nn.Conv2d(in_channels_list[0], out_channels_list[0], 1) if in_channels_list[0] != out_channels_list[0] else nn.Identity()
        self.out_adjust_p4 = nn.Conv2d(in_channels_list[1], out_channels_list[1], 1) if in_channels_list[1] != out_channels_list[1] else nn.Identity()
        self.out_adjust_p5 = nn.Conv2d(in_channels_list[2], out_channels_list[2], 1) if in_channels_list[2] != out_channels_list[2] else nn.Identity()

    def forward(self, features):
        """
        Args:
            features: 包含6个特征的列表或元组 [rgb_p3, rgb_p4, rgb_p5, ir_p3, ir_p4, ir_p5]
                     或者是字典 {'rgb': [p3, p4, p5], 'ir': [p3, p4, p5]}
        Returns:
            fused_features: 融合后的3个特征列表 [fused_p3, fused_p4, fused_p5]
        """
        # 处理不同格式的输入
        if isinstance(features, (list, tuple)):
            if len(features) == 6:
                rgb_p3, rgb_p4, rgb_p5, ir_p3, ir_p4, ir_p5 = features
            elif len(features) == 2 and isinstance(features[0], (list, tuple)) and isinstance(features[1], (list, tuple)):
                # 格式为 ([rgb_p3, rgb_p4, rgb_p5], [ir_p3, ir_p4, ir_p5])
                rgb_feats, ir_feats = features
                rgb_p3, rgb_p4, rgb_p5 = rgb_feats
                ir_p3, ir_p4, ir_p5 = ir_feats
            else:
                raise ValueError(f"Expected 6 features or 2 lists of 3 features, got {len(features)}")
        elif isinstance(features, dict):
            rgb_feats = features['rgb']
            ir_feats = features['ir']
            rgb_p3, rgb_p4, rgb_p5 = rgb_feats
            ir_p3, ir_p4, ir_p5 = ir_feats
        else:
            raise ValueError("Input must be a list/tuple of 6 features or a dict with 'rgb' and 'ir' keys")

        # 对齐IR特征通道
        ir_p3_aligned = self.align_ir_p3(ir_p3)
        ir_p4_aligned = self.align_ir_p4(ir_p4)
        ir_p5_aligned = self.align_ir_p5(ir_p5)

        # 分别在各尺度上进行融合
        fused_p3 = self.fuse_p3(rgb_p3, ir_p3_aligned)
        fused_p4 = self.fuse_p4(rgb_p4, ir_p4_aligned)
        fused_p5 = self.fuse_p5(rgb_p5, ir_p5_aligned)

        # 调整输出通道
        fused_p3 = self.out_adjust_p3(fused_p3)
        fused_p4 = self.out_adjust_p4(fused_p4)
        fused_p5 = self.out_adjust_p5(fused_p5)

        return [fused_p3, fused_p4, fused_p5]


# 为了兼容性，添加别名
NASFuse = NAS_Fuse
