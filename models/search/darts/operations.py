# import torch
# import torch.nn as nn
# import torch.nn.functional as F
#
# from .genotypes import *
#
# OPS = {
#     'none': lambda C, L, args: Zero(),
#     'fc_relu': lambda C, L, args: FC_Relu(C, L, args),
#     'fc_mish': lambda C, L, args: FC_Mish(C, L, args),
#     'skip': lambda C, L, args: Identity()
# }
#
# class Zero(nn.Module):
#     def __init__(self):
#         super(Zero, self).__init__()
#
#     def forward(self, x):
#         out = x.mul(0.)
#         return out
#
# class FC_Relu(nn.Module):
#     def __init__(self, C, L, args):
#         super(FC_Relu, self).__init__()
#         self.linear = nn.Linear(C, C)
#         self.bn = nn.BatchNorm1d(C)
#         self.dropout = nn.Dropout(args.drpt)
#
#     def forward(self, x):
#         # print(x.shape)
#         out = x.transpose(1, 2)
#         out = self.linear(out)
#         out = out.transpose(1, 2)
#         # print(out.shape)
#         out = F.relu(out)
#         out = self.bn(out)
#         out = self.dropout(out)
#         return out
#
# class Mish(nn.Module):
#     def __init__(self):
#         super(Mish, self).__init__()
#
#     def forward(self, x):
#         out = x * (torch.tanh(F.softplus(x)))
#         return out
#
# class FC_Mish(nn.Module):
#     def __init__(self, C, L, args):
#         super(FC_Mish, self).__init__()
#         self.linear = nn.Linear(C, C)
#         self.mish = Mish()
#         self.bn = nn.BatchNorm1d(C)
#         self.dropout = nn.Dropout(args.drpt)
#
#     def forward(self, x):
#         # print(x.shape)
#         out = x.transpose(1, 2)
#         out = self.linear(out)
#         out = out.transpose(1, 2)
#         # print(out.shape)
#         out = self.mish(out)
#         out = self.bn(out)
#         out = self.dropout(out)
#         return out
#
# # step node operation
# class Attention(nn.Module):
#     def __init__(self, embed_dim, num_heads, drpt):
#         super(Attention, self).__init__()
#         self.attn = nn.MultiheadAttention(embed_dim, num_heads, drpt)
#     def forward(self, q, k, v):
#         q = q.transpose(0, 1)
#         k = k.transpose(0, 1)
#         v = v.transpose(0, 1)
#
#         q = q.transpose(0, 2)
#         k = k.transpose(0, 2)
#         v = v.transpose(0, 2)
#
#         out = self.attn(q, k, v, need_weights = False)[0]
#
#         out = out.transpose(0, 2)
#         out = out.transpose(0, 1)
#
#         return out
#
# class Identity(nn.Module):
#     def __init__(self):
#         super(Identity, self).__init__()
#
#     def forward(self, x):
#         return x
#
# class FusionMixedOp(nn.Module):
#
#     def __init__(self, C, L, args):
#         super().__init__()
#         self._ops = nn.ModuleList()
#         for primitive in PRIMITIVES:
#             op = OPS[primitive](C, L, args)
#             self._ops.append(op)
#
#     def forward(self, x, weights):
#         out = sum(w * op(x) for w, op in zip(weights, self._ops))
#         return out
# --- START OF FILE operations.py ---
import torch
import torch.nn as nn
import torch.nn.functional as F

from .genotypes import *

OPS = {
    'none': lambda C, L, args: Zero(),
    'skip': lambda C, L, args: Identity(),
    'conv_1x1': lambda C, L, args: Conv_Relu(C, kernel=1, args=args),
    'conv_3x3': lambda C, L, args: Conv_Relu(C, kernel=3, args=args),
    'spatial_attn': lambda C, L, args: SpatialAttention(C),
    'channel_attn': lambda C, L, args: ChannelAttention(C)
}

class Zero(nn.Module):
    def __init__(self):
        super(Zero, self).__init__()
    def forward(self, x):
        return x.mul(0.)

class Identity(nn.Module):
    def __init__(self):
        super(Identity, self).__init__()
    def forward(self, x):
        return x

class Conv_Relu(nn.Module):
    """标准的 2D 卷积 + BN + ReLU 特征提取"""
    def __init__(self, C, kernel=3, args=None):
        super(Conv_Relu, self).__init__()
        self.conv = nn.Conv2d(C, C, kernel_size=kernel, padding=kernel//2, bias=False)
        self.bn = nn.BatchNorm2d(C)
        self.relu = nn.ReLU(inplace=False)
        # 如果 args 里有 dropout 配置，则应用二维 Dropout
        self.dropout = nn.Dropout2d(args.drpt) if hasattr(args, 'drpt') else nn.Identity()

    def forward(self, x):
        return self.dropout(self.relu(self.bn(self.conv(x))))

class SpatialAttention(nn.Module):
    """跨模态空间注意力，寻找红外与可见光中最关键的响应区域"""
    def __init__(self, C):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.bn = nn.BatchNorm2d(1)

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attn = torch.sigmoid(self.bn(self.conv(torch.cat([avg_out, max_out], dim=1))))
        return x * attn

class ChannelAttention(nn.Module):
    """通道注意力机制，自适应校准特征通道的重要性"""
    def __init__(self, C, reduction=4):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(C, C // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(C // reduction, C, 1, bias=False)
        )

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        attn = torch.sigmoid(avg_out + max_out)
        return x * attn

class FusionMixedOp(nn.Module):
    def __init__(self, C, L, args):
        super().__init__()
        self._ops = nn.ModuleList()
        for primitive in PRIMITIVES:
            op = OPS[primitive](C, L, args)
            self._ops.append(op)

    def forward(self, x, weights):
        out = sum(w * op(x) for w, op in zip(weights, self._ops))
        return out