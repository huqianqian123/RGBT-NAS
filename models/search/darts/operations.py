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
# --- 在 operations.py 顶部添加 ---
def channel_shuffle(x, groups):
    """
    通道洗牌机制，用于打乱未被处理的通道和被处理的通道，促进信息交互
    """
    batchsize, num_channels, height, width = x.data.size()
    channels_per_group = num_channels // groups
    # reshape
    x = x.view(batchsize, groups, channels_per_group, height, width)
    # transpose
    x = torch.transpose(x, 1, 2).contiguous()
    # flatten
    x = x.view(batchsize, -1, height, width)
    return x

OPS = {
    'none': lambda C, L, args: Zero(),
    'skip': lambda C, L, args: Identity(),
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

# class FusionMixedOp(nn.Module):
#     def __init__(self, C, L, args):
#         super().__init__()
#         self._ops = nn.ModuleList()
#         for primitive in PRIMITIVES:
#             op = OPS[primitive](C, L, args)
#             self._ops.append(op)
#
#     def forward(self, x, weights):
#         out = sum(w * op(x) for w, op in zip(weights, self._ops))
# class FusionMixedOp(nn.Module):
#     def __init__(self, C, L, args):
#         super().__init__()
#         self._ops = nn.ModuleList()
#         for primitive in PRIMITIVES:
#             op = OPS[primitive](C, L, args)
#             self._ops.append(op)
#
#     def forward(self, x, weights):
#         out = sum(w * op(x) for w, op in zip(weights, self._ops))
#         # if weights.dim() > 0:
#         #     # Gumbel-Softmax hard=True 时，weights 会是 One-hot 向量 (例如[0, 1, 0, 0])
#         #     # 我们找出为 1 的那个操作的索引
#         #     idx = weights.argmax(dim=-1).item()
#         #     # 【核心】：只进行被选中的那个操作的前向传播！
#         #     out = self._ops[idx](x)
#         #     # 乘以对应权重，确保梯度能回传给架构参数 (alpha)
#         #     return weights[idx] * out
#         # else:
#         #     # 兼容非搜索阶段
#         #     return self._ops[0](x) # 根据实际逻辑处理
#         return out
#         return out
# --- 修改 operations.py 中的 FusionMixedOp ---

class FusionMixedOp(nn.Module):
    def __init__(self, C, L, args, reduction=8):
        super().__init__()
        self.reduction = reduction  # 默认抽取 1/4 通道，极大降低显存
        self.C = C
        self.C_sampled = C // reduction

        self._ops = nn.ModuleList()
        # 【重要】：这里的算子初始化，通道数变成了 C // 4！参数量直降 75%！
        for primitive in PRIMITIVES:
            op = OPS[primitive](self.C_sampled, L, args)
            self._ops.append(op)

    def forward(self, x, weights):
        if weights.dim() == 0:
            return self._ops[0](x)  # 非搜索阶段或无权重的兜底

        # 1. Saliency-Guided 显著性评估：计算每个通道的空间方差
        # 维度变化: [B, C, H, W] -> [B, C] -> [C] (对 Batch 取平均，保持同一个 Batch 抽取相同通道)
        channel_variance = torch.var(x, dim=(2, 3)).mean(dim=0)

        # 2. 获取方差最大的 Top-K (1/4) 通道的索引
        _, topk_idx = torch.topk(channel_variance, self.C_sampled)

        # 3. 物理切片分离 (Physical Slicing)：真正的降低显存，只取这 1/4 通道！
        x_salient = x[:, topk_idx, :, :]

        # 4. Gumbel-Softmax 单路径极速前向传播
        idx = weights.argmax(dim=-1).item()  # 找出被选中的操作 (0, 1, 2...)
        # 只有被选中的那一个操作参与计算，且只处理 1/4 通道！速度极快！
        out_salient = self._ops[idx](x_salient) * weights[idx]

        # 5. 特征回填：将被 NAS 操作处理过的显著性特征放回原位，非显著性特征走 skip connection (Identity)
        # 用 clone() 防止 inplace 操作报错
        out = x.clone()
        out[:, topk_idx, :, :] = out_salient

        # 6. 通道洗牌：确保显著特征与非显著特征在下一层能混合
        out = channel_shuffle(out, groups=self.reduction)

        return out
