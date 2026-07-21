import os
import graphviz
from models.search.darts.visualize import plot
class Plotter:
    def __init__(self, args):
        self.args = args
        # 确保存储目录存在
        self.save_dir = os.path.join(args.save, 'architectures')
        os.makedirs(self.save_dir, exist_ok=True)

    def plot(self, genotype, filename, task='rgbt'):
        """
        根据 genotype 绘制计算图
        :param genotype: 可以是单个 Genotype 对象，也可以是 {'P3': ..., 'P4': ...} 字典
        :param filename: 保存路径（不含后缀）
        :param task: 任务类型，用于区分颜色或标签
        """
        if isinstance(genotype, dict):
            # 如果是字典，为每个尺度分别绘图
            for scale, geno in genotype.items():
                full_filename = f"{filename}_{scale}"
                plot( genotype,
                full_filename,
                self.args,
                task)
        else:
            plot(genotype,
                 filename,
                 self.args,
                 task)
    # def _plot_single_cell(self, genotype, filename, title="Cell"):
    #     g = graphviz.Digraph(
    #         format='pdf',
    #         edge_attr=dict(fontsize='20', fontname="times"),
    #         node_attr=dict(style='filled', shape='rect', align='center', fontsize='20', height='0.5', width='0.5', penwidth='2'),
    #         engine='dot'
    #     )
    #     g.body.append('rankdir=LR')
    #     g.attr(label=title, labelloc='t', fontsize='30')
    #
    #     # 定义输入节点 (0-5 对应 RGB/IR 的 P3-P5)
    #     input_names = ['RGB-P3', 'RGB-P4', 'RGB-P5', 'IR-P3', 'IR-P4', 'IR-P5']
    #     for i in range(len(input_names)):
    #         g.node(str(i), fillcolor='lightblue')
    #
    #     # 绘制中间节点和边
    #     assert len(genotype.normal) == len(genotype.reduce) # 假设 normal 和 reduce 结构一致或只画一种
    #
    #     # 这里以 normal 为例，你可以根据需要选择绘制哪一部分
    #     steps = len(genotype.normal)
    #     node_offset = len(input_names)
    #
    #     all_nodes = list(range(node_offset))
    #
    #     for step_idx, (step_ops, step_inputs) in enumerate(genotype.normal):
    #         current_node_id = node_offset + step_idx
    #         all_nodes.append(current_node_id)
    #
    #         # 节点颜色：越往后颜色越深
    #         color_val = 255 - int(200 * (step_idx / steps))
    #         g.node(str(current_node_id), fillcolor=f'#{color_val:02x}{color_val:02x}FF')
    #
    #         for op_name, input_idx in zip(step_ops, step_inputs):
    #             # 边的标签是操作名称 (e.g., 'add', 'conv_3x3')
    #             # 如果输入是原始输入节点，用蓝色；如果是中间节点，用灰色线
    #             if input_idx < len(input_names):
    #                 g.edge(str(input_idx), str(current_node_id), label=op_name, color='blue')
    #             else:
    #                 g.edge(str(input_idx), str(current_node_id), label=op_name, color='gray')
    #
    #     # 输出节点 (Concat 所有未连接的节点)
    #     g.node('out', label='Output', fillcolor='darkorange', shape='doubleoctagon')
    #     # 简单的逻辑：将所有节点连向输出，或者根据 genotype.concat 连接
    #     # 假设 genotype 有 concat 属性指示哪些节点被输出
    #     if hasattr(genotype, 'concat'):
    #         for c_idx in genotype.concat:
    #             g.edge(str(c_idx), 'out', color='red', penwidth='3')
    #     else:
    #         # 默认最后两个节点输出
    #         for n in all_nodes[-2:]:
    #             g.edge(str(n), 'out', color='red', penwidth='3')
    #
    #     try:
    #         g.render(filename, view=False, cleanup=True)
    #         print(f"Architecture plot saved to {filename}.pdf")
    #     except Exception as e:
    #         print(f"Failed to plot architecture: {e}")
