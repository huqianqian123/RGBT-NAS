# # from collections import namedtuple
# #
# # Genotype = namedtuple('Genotype', 'edges steps concat')
# # StepGenotype = namedtuple('StepGenotype', 'inner_edges inner_steps inner_concat')
# #
# # PRIMITIVES = [
# #     'none',
# #     'skip'
# # ]
# #
# # STEP_EDGE_PRIMITIVES = [
# #     'none',
# #     'skip'
# # ]
# #
# # STEP_STEP_PRIMITIVES = [
# #     'Sum',
# #     'ConcatConv',
# #     'ConvGLU',
# #     'MaxFusion',
# #     'GateAdd',
# #     'SoftmaxGate',
# #     'AttentionSym',
# # ]
from collections import namedtuple

Genotype = namedtuple('Genotype', 'edges steps concat')
StepGenotype = namedtuple('StepGenotype', 'inner_edges inner_steps inner_concat')

PRIMITIVES = [
    'none',
    'skip',
]

STEP_EDGE_PRIMITIVES = [
    'none',
    'skip',
]
#
# STEP_STEP_PRIMITIVES = [
#     'Sum',
#     'Prod',
#     'Max',
#     'ConcatConv',
#     'ConvGLU',
#     'Add_Conv',
#     'SpatialGate',
#     'ChannelGate',
#     'Attn_Add'
# ]
#
# # STEP_STEP_PRIMITIVES = [
# #     'sum',
# #     'scale_dot_attn',
# #     'cat_conv_glu',
# #     'cat_conv_relu'
# # ]
#
# # new_op_dict = {
# #     'sum': 'Sum',
# #     'scale_dot_attn': 'ScaleDotAttn',
# #     'cat_conv_glu': 'LinearGLU',
# #     'cat_conv_relu': 'ConcatFC'
# # }
STEP_STEP_PRIMITIVES = [
    # --- 基础线性融合 (2个) ---
    'Sum',  # 平等融合：逐元素相加
    'WeightedSum',  # 自适应加权：基于联合特征动态调整权重

    # --- 通道级融合 (2个) ---
    'ConcatConv',  # 全通道拼接+1x1压缩：保留所有信息
    'ChannelAttnFusion',  # 通道注意力重标定：SE风格联合校准

    # --- 互调制融合 (2个) ---  # 替代bmm注意力，显存友好
    'EfficientMutualFusion',  # 通道互调制：全局描述符互相引导，O(CHW)
    'EfficientCrossFusion',  # 空间压缩交互：低分辨率交互后恢复，O(CHW/r²)

    # --- 空间选择性融合 (1个) ---
    'SpatialSelectiveFusion',  # 空间软掩码：逐像素选择重要模态，O(CHW)

    # --- 门控/动态融合 (2个) ---
    'ConvGLU',  # 门控线性单元：动态选择信息流
    'ModalityGate',  # 模态自适应门控：全局场景感知+局部细节保留

    # --- 频域/差异融合 (2个) ---
    'FrequencyFusion',  # 频域分离融合：低频结构+高频细节分别处理
    'DifferenceFusion',  # 差异感知融合：显式建模共同信息与差异信息
]