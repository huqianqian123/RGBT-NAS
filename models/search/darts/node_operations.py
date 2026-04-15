# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import math
#
# from .genotypes import *
#
# # all node operations has two input and one output, 2C -> C
# STEP_STEP_OPS = {
#     'Sum': lambda C, L, args: Sum(),
#     'ScaleDotAttn': lambda C, L, args: ScaledDotAttn(C, L),
#     'LinearGLU': lambda C, L, args: LinearGLU(C, args),
#     'ConcatFC': lambda C, L, args: ConcatFC(C, args)
# }
#
# class Sum(nn.Module):
#     def __init__(self):
#         super().__init__()
#     def forward(self, x, y):
#         return x + y
#
# class LinearGLU(nn.Module):
#     def __init__(self, C, args):
#         super().__init__()
#         # 1x1 conv1d
#         self.conv = nn.Conv1d(2*C, 2*C, 1, 1)
#         self.bn = nn.BatchNorm1d(2*C)
#         self.dropout = nn.Dropout(args.drpt)
#
#     def forward(self, x, y):
#         # concat on channels
#         out = torch.cat([x, y], dim=1)
#         out = self.conv(out)
#         out = self.bn(out)
#         # print(out.shape)
#         # apply glu on channel dim
#         out = F.glu(out, dim=1)
#         out = self.dropout(out)
#         return out
#
# class ConcatFC(nn.Module):
#     def __init__(self, C, args):
#         super().__init__()
#         # 1x1 conv1d
#         self.conv = nn.Conv1d(2*C, C, 1, 1)
#         self.bn = nn.BatchNorm1d(C)
#         self.dropout = nn.Dropout(args.drpt)
#
#     def forward(self, x, y):
#         # concat on channels
#         out = torch.cat([x, y], dim=1)
#         out = self.conv(out)
#         out = self.bn(out)
#         out = F.relu(out)
#         out = self.dropout(out)
#         return out
#
# class Mish(nn.Module):
#     def __init__(self):
#         super().__init__()
#
#     def forward(self, x):
#         out = x * (torch.tanh(F.softplus(x)))
#         return out
#
# class CatConvMish(nn.Module):
#     def __init__(self, C, args):
#         super().__init__()
#         # 1x1 conv1d
#         self.conv = nn.Conv1d(2*C, C, 1, 1)
#         self.bn = nn.BatchNorm1d(C)
#         self.dropout = nn.Dropout(args.drpt)
#         self.mish = Mish()
#
#     def forward(self, x, y):
#         # concat on channels
#         out = torch.cat([x, y], dim=1)
#         out = self.conv(out)
#         out = self.bn(out)
#         out = self.mish(out)
#         out = self.dropout(out)
#         return out
#
# class ScaledDotAttn(nn.Module):
#     ''' Scaled Dot-Product Attention '''
#
#     def __init__(self, C, L):
#         super().__init__()
#         self.dropout = nn.Dropout(0.1)
#         self.ln = nn.LayerNorm([C, L])
#
#     def forward(self, x, y):
#         # trans pose C to last dim
#         q = x.transpose(1, 2)
#         k = y
#         v = y.transpose(1, 2)
#
#         d_k = q.size(-1)
#         scores = torch.matmul(q, k) / math.sqrt(d_k)
#
#         attn = F.softmax(scores, dim=-1)
#         out = torch.matmul(attn, v)
#
#         out = out.transpose(1, 2)
#         out = self.dropout(out)
#         out = self.ln(out)
#
#         return out
#
# class NodeMixedOp(nn.Module):
#     def __init__(self, C, L, args):
#         super().__init__()
#         self._ops = nn.ModuleList()
#         for primitive in STEP_STEP_PRIMITIVES:
#             op = STEP_STEP_OPS[primitive](C, L, args)
#             self._ops.append(op)
#
#     def forward(self, x, y, weights):
#         out = sum(w * op(x, y) for w, op in zip(weights, self._ops))
#         return out
# --- START OF FILE node_operations.py ---
import torch
import torch.nn as nn
import torch.nn.functional as F

from .genotypes import *

# all node operations has two input and one output, 2C -> C
STEP_STEP_OPS = {
    'Sum': lambda C, L, args: Sum(),
    'ConcatConv': lambda C, L, args: ConcatConv(C, args),
    'ConvGLU': lambda C, L, args: ConvGLU(C, args),
    'SpatialAttnFusion': lambda C, L, args: SpatialAttnFusion(C, args)
}


class Sum(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        return x + y


class ConcatConv(nn.Module):
    """经典的 Concat 拼接后 1x1 卷积降维"""

    def __init__(self, C, args):
        super().__init__()
        self.conv = nn.Conv2d(2 * C, C, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(C)
        self.dropout = nn.Dropout2d(args.drpt) if hasattr(args, 'drpt') else nn.Identity()

    def forward(self, x, y):
        # 在通道维度拼接
        out = torch.cat([x, y], dim=1)
        out = F.relu(self.bn(self.conv(out)))
        return self.dropout(out)


class ConvGLU(nn.Module):
    """门控线性单元融合：允许模型动态决定哪些特征通道可以流过"""

    def __init__(self, C, args):
        super().__init__()
        self.conv = nn.Conv2d(2 * C, 2 * C, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(2 * C)
        self.dropout = nn.Dropout2d(args.drpt) if hasattr(args, 'drpt') else nn.Identity()

    def forward(self, x, y):
        out = torch.cat([x, y], dim=1)
        out = self.bn(self.conv(out))
        # 沿着通道维度进行 GLU 操作，通道数自适应从 2C 变回 C
        out = F.glu(out, dim=1)
        return self.dropout(out)


class SpatialAttnFusion(nn.Module):
    """跨模态注意力融合：通过提取两路特征的空间极值进行相互引导"""

    def __init__(self, C, args=None):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.bn = nn.BatchNorm2d(1)

    def forward(self, x, y):
        # 比如 x 是红外，y 是可见光，利用它们一起生成一张空间注意力掩码
        x_avg = torch.mean(x, dim=1, keepdim=True)
        y_max, _ = torch.max(y, dim=1, keepdim=True)

        attn = torch.sigmoid(self.bn(self.conv(torch.cat([x_avg, y_max], dim=1))))

        # 融合逻辑：红外加权部分区域，可见光补充其余区域
        return x * attn + y * (1 - attn)


class NodeMixedOp(nn.Module):
    def __init__(self, C, L, args):
        super().__init__()
        self._ops = nn.ModuleList()
        for primitive in STEP_STEP_PRIMITIVES:
            op = STEP_STEP_OPS[primitive](C, L, args)
            self._ops.append(op)

    def forward(self, x, y, weights):
        out = sum(w * op(x, y) for w, op in zip(weights, self._ops))
        return out