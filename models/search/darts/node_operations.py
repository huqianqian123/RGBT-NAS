import torch
import torch.nn as nn
import torch.nn.functional as F
from .genotypes import *
from .operations import channel_shuffle

# 算子注册表
STEP_STEP_OPS = {
    'Sum': lambda C, L, args: Sum(),
    'WeightedSum': lambda C, L, args: WeightedSum(C, args),
    'ConcatConv': lambda C, L, args: ConcatConv(C, args),
    'ChannelAttnFusion': lambda C, L, args: ChannelAttnFusion(C, args),
    'EfficientMutualFusion': lambda C, L, args: EfficientMutualFusion(C, args),
    'EfficientCrossFusion': lambda C, L, args: EfficientCrossFusion(C, args),
    'SpatialSelectiveFusion': lambda C, L, args: SpatialSelectiveFusion(C, args),
    'ConvGLU': lambda C, L, args: ConvGLU(C, args),
    'ModalityGate': lambda C, L, args: ModalityGate(C, args),
    'FrequencyFusion': lambda C, L, args: FrequencyFusion(C, args),
    'DifferenceFusion': lambda C, L, args: DifferenceFusion(C, args),
}

# ========== 基础对称融合 ==========

class Sum(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x, y):
        return x + y

class WeightedSum(nn.Module):
    def __init__(self, C, args):
        super().__init__()
        self.weight_gen = nn.Sequential(
            nn.Conv2d(2*C, C, 1), nn.ReLU(inplace=True),
            nn.Conv2d(C, 2, 1)
        )
        self.out = nn.Sequential(
            nn.Conv2d(2*C, C, 1), nn.BatchNorm2d(C)
        )
    def forward(self, x, y):
        w = self.weight_gen(torch.cat([x, y], dim=1))
        w = F.softmax(w, dim=1)
        w1, w2 = w[:, 0:1], w[:, 1:2]
        fused = w1 * x + w2 * y
        return self.out(torch.cat([fused, x * y], dim=1))

class ConcatConv(nn.Module):
    def __init__(self, C, args):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2*C, C, 1, bias=False),
            nn.BatchNorm2d(C), nn.ReLU(inplace=True)
        )
        self.dropout = nn.Dropout2d(args.drpt) if (args is not None and hasattr(args, 'drpt')) else nn.Identity()
    def forward(self, x, y):
        return self.dropout(self.conv(torch.cat([x, y], dim=1)))

# ========== 通道注意力融合 ==========

class ChannelAttnFusion(nn.Module):
    def __init__(self, C, args, reduction=4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(2*C, C//reduction, 1), nn.ReLU(inplace=True),
            nn.Conv2d(C//reduction, 2*C, 1)
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(2*C, C, 1), nn.BatchNorm2d(C)
        )
    def forward(self, x, y):
        concat = torch.cat([x, y], dim=1)
        avg = self.avg_pool(concat)
        max_ = self.max_pool(concat)
        feat = avg + max_
        weights = torch.sigmoid(self.fc(feat))
        w_x = weights[:, :x.size(1), :, :]
        w_y = weights[:, x.size(1):, :, :]
        x_enh = x * w_x
        y_enh = y * w_y
        return self.fusion(torch.cat([x_enh, y_enh], dim=1))

# ========== 高效互融合 ==========

class EfficientMutualFusion(nn.Module):
    def __init__(self, C, args):
        super().__init__()
        self.C_reduced = max(C // 4, 8)
        self.desc = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(C, self.C_reduced, 1), nn.ReLU(inplace=True)
            ),
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(C, self.C_reduced, 1), nn.ReLU(inplace=True)
            )
        ])
        self.modulate = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(C + self.C_reduced, C, 1),
                nn.BatchNorm2d(C), nn.Sigmoid()
            ),
            nn.Sequential(
                nn.Conv2d(C + self.C_reduced, C, 1),
                nn.BatchNorm2d(C), nn.Sigmoid()
            )
        ])
        self.fusion = nn.Sequential(
            nn.Conv2d(2*C, C, 1), nn.BatchNorm2d(C)
        )
    def forward(self, x, y):
        d_x = self.desc[0](x)
        d_y = self.desc[1](y)
        d_x_up = d_x.expand(-1, -1, x.size(2), x.size(3))
        d_y_up = d_y.expand(-1, -1, y.size(2), y.size(3))
        mod_x = self.modulate[0](torch.cat([x, d_y_up], dim=1))
        mod_y = self.modulate[1](torch.cat([y, d_x_up], dim=1))
        x_enh = x * mod_x
        y_enh = y * mod_y
        return self.fusion(torch.cat([x_enh, y_enh], dim=1))

# ========== 高效交叉融合 ==========

class EfficientCrossFusion(nn.Module):
    def __init__(self, C, args, reduction=8):
        super().__init__()
        self.reduction = reduction
        self.compress = nn.Conv2d(C, C, 3, stride=reduction, padding=1)
        self.interact = nn.Sequential(
            nn.Conv2d(2*C, C, 1), nn.BatchNorm2d(C), nn.ReLU(inplace=True),
            nn.Conv2d(C, C, 1), nn.Sigmoid()
        )
        self.restore = nn.Sequential(
            nn.Conv2d(C, C, 1), nn.BatchNorm2d(C)
        )
        self.local = nn.Sequential(
            nn.Conv2d(2*C, C, 1), nn.BatchNorm2d(C)
        )
        self.gate = nn.Sequential(
            nn.Conv2d(2*C, 1, 1), nn.Sigmoid()
        )
    def forward(self, x, y):
        x_c = self.compress(x)
        y_c = self.compress(y)
        interact = self.interact(torch.cat([x_c, y_c], dim=1))
        interact_up = F.interpolate(interact, size=x.shape[2:], mode='bilinear', align_corners=False)
        global_branch = self.restore(interact_up)
        local_branch = self.local(torch.cat([x, y], dim=1))
        g_x = F.adaptive_avg_pool2d(x, 1)
        g_y = F.adaptive_avg_pool2d(y, 1)
        gate = self.gate(torch.cat([g_x, g_y], dim=1))
        return gate * global_branch + (1 - gate) * local_branch

# ========== 空间选择性融合 ==========

class SpatialSelectiveFusion(nn.Module):
    def __init__(self, C, args):
        super().__init__()
        self.spatial_weight = nn.Sequential(
            nn.Conv2d(2*C, C//2, 1), nn.ReLU(inplace=True),
            nn.Conv2d(C//2, 2, 1)
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(2*C, C, 1), nn.BatchNorm2d(C)
        )
    def forward(self, x, y):
        w = self.spatial_weight(torch.cat([x, y], dim=1))
        w = F.softmax(w, dim=1)
        w1, w2 = w[:, 0:1], w[:, 1:2]
        fused = w1 * x + w2 * y
        return self.fusion(torch.cat([fused, x * y], dim=1))

# ========== 门控融合 ==========

class ConvGLU(nn.Module):
    def __init__(self, C, args):
        super().__init__()
        self.conv = nn.Conv2d(2*C, 2*C, 1, bias=False)
        self.bn = nn.BatchNorm2d(2*C)
        self.dropout = nn.Dropout2d(args.drpt) if (args is not None and hasattr(args, 'drpt')) else nn.Identity()
    def forward(self, x, y):
        out = torch.cat([x, y], dim=1)
        out = self.bn(self.conv(out))
        out = F.glu(out, dim=1)
        return self.dropout(out)

class ModalityGate(nn.Module):
    """【修正】去掉 AdaptiveAvgPool2d，输入已经是全局特征"""
    def __init__(self, C, args):
        super().__init__()
        self.global_enc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(2*C, C//4), nn.ReLU(inplace=True),
            nn.Linear(C//4, 2), nn.Softmax(dim=1)
        )
        self.local_fusion = nn.Sequential(
            nn.Conv2d(2*C, C, 1), nn.BatchNorm2d(C), nn.ReLU(inplace=True)
        )
        self.residual_proj = nn.Sequential(
            nn.Conv2d(2*C, C, 1), nn.Sigmoid()
        )
    def forward(self, x, y):
        g_x = F.adaptive_avg_pool2d(x, 1)
        g_y = F.adaptive_avg_pool2d(y, 1)
        global_feat = torch.cat([g_x, g_y], dim=1)
        weights = self.global_enc(global_feat)
        w1 = weights[:, 0].view(-1, 1, 1, 1)
        w2 = weights[:, 1].view(-1, 1, 1, 1)
        global_fused = w1 * x + w2 * y
        local_fused = self.local_fusion(torch.cat([x, y], dim=1))
        residual = self.residual_proj(torch.cat([x, y], dim=1)) * (x + y) / 2
        return local_fused + residual

# ========== 频域融合 ==========

class FrequencyFusion(nn.Module):
    """【优化】去掉冗余的 AdaptiveAvgPool2d"""
    def __init__(self, C, args):
        super().__init__()
        self.lowpass = nn.AvgPool2d(3, stride=1, padding=1)
        self.low_fusion = nn.Sequential(
            nn.Conv2d(2*C, C, 1), nn.BatchNorm2d(C)
        )
        self.high_fusion = nn.Sequential(
            nn.Conv2d(2*C, C, 1), nn.BatchNorm2d(C)
        )
        self.freq_gate = nn.Sequential(
            nn.Conv2d(2*C, C//4, 1), nn.ReLU(inplace=True),
            nn.Conv2d(C//4, 1, 1), nn.Sigmoid()
        )
        self.out = nn.Sequential(
            nn.Conv2d(2*C, C, 1), nn.BatchNorm2d(C)
        )
    def forward(self, x, y):
        low_x, low_y = self.lowpass(x), self.lowpass(y)
        high_x, high_y = x - low_x, y - low_y
        low_fused = self.low_fusion(torch.cat([low_x, low_y], dim=1))
        high_fused = self.high_fusion(torch.cat([high_x, high_y], dim=1))
        g_x = F.adaptive_avg_pool2d(x, 1)
        g_y = F.adaptive_avg_pool2d(y, 1)
        gate = self.freq_gate(torch.cat([g_x, g_y], dim=1))
        combined = torch.cat([
            gate * low_fused + (1 - gate) * high_fused,
            x * y
        ], dim=1)
        return self.out(combined)

# ========== 差异感知融合 ==========

class DifferenceFusion(nn.Module):
    def __init__(self, C, args):
        super().__init__()
        self.diff_enc = nn.Sequential(
            nn.Conv2d(C, C//2, 1), nn.BatchNorm2d(C//2), nn.ReLU(inplace=True)
        )
        self.common_enc = nn.Sequential(
            nn.Conv2d(C, C//2, 1), nn.BatchNorm2d(C//2), nn.ReLU(inplace=True)
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(2*C, C, 1), nn.BatchNorm2d(C)
        )
    def forward(self, x, y):
        common = torch.min(x, y)
        diff = torch.abs(x - y)
        common_feat = self.common_enc(common)
        diff_feat = self.diff_enc(diff)
        return self.fusion(torch.cat([common_feat, diff_feat, x*y], dim=1))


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
# ========== NodeMixedOp ==========

class NodeMixedOp(nn.Module):
    def __init__(self, C, L, args, reduction=8):
        super().__init__()
        self.reduction = reduction
        self.C = C
        self.C_sampled = C // reduction

        self._ops = nn.ModuleList()
        for primitive in STEP_STEP_PRIMITIVES:
            op = STEP_STEP_OPS[primitive](self.C_sampled, L, args)
            self._ops.append(op)

    def forward(self, x, y, weights):
        # 联合显著性评估：计算两个输入特征的通道方差之和
        var_x = torch.var(x, dim=(2, 3)).mean(dim=0)
        var_y = torch.var(y, dim=(2, 3)).mean(dim=0)
        joint_var = var_x + var_y

        _, topk_idx = torch.topk(joint_var, self.C_sampled)

        # 物理切片分离 (只保留显著通道)
        x_salient = x[:, topk_idx, :, :]
        y_salient = y[:, topk_idx, :, :]

        # 单路径执行 (选择权重最大的算子)
        idx = weights.argmax(dim=-1).item()
        out_salient = self._ops[idx](x_salient, y_salient) * weights[idx]

        # 特征回填：被处理的显著通道用输出替换，其余保持原样
        out = x.clone()
        out[:, topk_idx, :, :] = out_salient

        # 通道洗牌 (促进信息混合)
        out = channel_shuffle(out, groups=self.reduction)
        return out