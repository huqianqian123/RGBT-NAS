import torch
import torch.nn as nn
from models.search.darts.model_search import FusionNetwork
import torch.nn.functional as F

class NASBridge(nn.Module):
    """
    这个类作为连接 YOLOv11 和 BM-NAS 的桥梁
    """

    def __init__(self, args):
        super().__init__()
        # 定义你的 NAS 搜索网络
        self.fusion_net = FusionNetwork(
            steps=args.steps,
            multiplier=args.multiplier,
            num_input_nodes=6,  # 3个RGB层 + 3个IR层
            num_keep_edges=2,
            args=args
        )

    def forward(self, rgb_feats, ir_feats):
        # 1. 尺度对齐：确保所有层缩放到同一个尺寸 (如 P4: 40x40)
        # 这一步对于 NAS 的混合算子计算至关重要
        aligned_rgb = [F.interpolate(f, size=(40, 40), mode='bilinear') for f in rgb_feats]
        aligned_ir = [F.interpolate(f, size=(40, 40), mode='bilinear') for f in ir_feats]

        # 2. 传给 NAS 搜索单元
        # 返回 Fusion 后的特征
        return self.fusion_net(aligned_rgb + aligned_ir)