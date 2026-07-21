import os
import shutil
import argparse
from pathlib import Path

def parse_txt(file_list_path):
    """读取txt文件，返回文件名列表（去掉扩展名）"""
    with open(file_list_path, 'r') as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]
    # 去掉扩展名（如果有）
    base_names = [Path(line).stem for line in lines]
    return base_names

def ensure_dir(path):
    """创建目录（如果不存在）"""
    Path(path).mkdir(parents=True, exist_ok=True)

def copy_or_move_file(src, dst, action='copy'):
    """复制或移动文件"""
    if action == 'copy':
        shutil.copy2(src, dst)
    elif action == 'move':
        shutil.move(src, dst)
    else:
        raise ValueError("action must be 'copy' or 'move'")

def split_dataset(src_root, dst_root, txt_path,
                  visible_ext='.png', infrared_ext='.png', label_ext='.png',
                  action='copy', keep_structure=True):
    """
    根据txt文件划分数据集

    Args:
        src_root: 原始数据集根目录，应包含 visible, infrared, labels 三个子目录
        dst_root: 目标数据集根目录（例如 train/val/test）
        txt_path: 记录需要划分的文件名的txt文件（每行一个basename）
        visible_ext: 可见光图像扩展名，如 '.jpg', '.png'
        infrared_ext: 红外图像扩展名
        label_ext: 标签文件扩展名，如 '.txt', '.png'
        action: 'copy' 或 'move'，表示复制还是移动文件
        keep_structure: 是否保持子目录结构（visible, infrared, labels）
    """
    # 读取需要处理的文件 basename 列表
    basenames = parse_txt(txt_path)
    if not basenames:
        print(f"警告：{txt_path} 中没有有效的文件名")
        return

    # 原始子目录路径
    src_visible = Path(src_root) / 'RGB'
    src_infrared = Path(src_root) / 'TIR'
    src_labels = Path(src_root) / 'seg_annos'
    split_name = Path(txt_path).stem
    # 目标子目录路径
    if keep_structure:
        dst_visible = Path(dst_root) / 'images' / split_name
        dst_infrared = Path(dst_root) / 'image' / split_name
        dst_labels = Path(dst_root) / 'labels' / split_name
        ensure_dir(dst_visible)
        ensure_dir(dst_infrared)
        ensure_dir(dst_labels)
    else:
        dst_visible = dst_infrared = dst_labels = Path(dst_root)

    # 统计成功/失败数量
    stats = {'visible': 0, 'infrared': 0, 'labels': 0, 'missing': []}

    for name in basenames:
        # 可见光图像
        src_v = src_visible / f"{name}{visible_ext}"
        dst_v = dst_visible / f"{name}{visible_ext}"
        if src_v.exists():
            copy_or_move_file(src_v, dst_v, action)
            stats['visible'] += 1
        else:
            stats['missing'].append(f"visible/{name}{visible_ext}")

        # 红外图像
        src_i = src_infrared / f"{name}{infrared_ext}"
        dst_i = dst_infrared / f"{name}{infrared_ext}"
        if src_i.exists():
            copy_or_move_file(src_i, dst_i, action)
            stats['infrared'] += 1
        else:
            stats['missing'].append(f"infrared/{name}{infrared_ext}")

        # 标签
        src_l = src_labels / f"{name}{label_ext}"
        dst_l = dst_labels / f"{name}{label_ext}"
        if src_l.exists():
            copy_or_move_file(src_l, dst_l, action)
            stats['labels'] += 1
        else:
            stats['missing'].append(f"labels/{name}{label_ext}")

    # 输出统计信息
    print(f"处理完成: {txt_path} -> {dst_root}")
    print(f"  可见光: {stats['visible']} / {len(basenames)}")
    print(f"  红外:   {stats['infrared']} / {len(basenames)}")
    print(f"  标签:   {stats['labels']} / {len(basenames)}")
    if stats['missing']:
        print(f"  缺失文件 (共 {len(stats['missing'])} 个):")
        for miss in stats['missing'][:10]:  # 最多显示10个
            print(f"    - {miss}")
        if len(stats['missing']) > 10:
            print(f"    ... 共 {len(stats['missing'])} 个缺失")

def main():
    parser = argparse.ArgumentParser(description='根据txt文件划分可见光、红外图像及标签数据集')
    parser.add_argument('--src_root', type=str, default='D:/EXPR/data/Kust4k', help='原始数据集根目录，包含 visible, infrared, labels 三个子目录')
    parser.add_argument('--dst_root', type=str, default='D:/EXPR/data/Kust4k',
                        help='目标数据集根目录（如 train/）')
    parser.add_argument('--txt', type=str, default='D:/EXPR/data/Kust4k/test.txt',
                        help='包含需要划分的文件名列表的txt文件（每行一个basename，可带扩展名）')
    parser.add_argument('--visible_ext', type=str, default='.png',
                        help='可见光图像扩展名（默认 .png）')
    parser.add_argument('--infrared_ext', type=str, default='.png',
                        help='红外图像扩展名（默认 .png）')
    parser.add_argument('--label_ext', type=str, default='.png',
                        help='标签文件扩展名（默认 .png）')
    parser.add_argument('--action', choices=['copy', 'move'], default='copy',
                        help='操作类型：复制(copy)或移动(move)，默认复制')
    parser.add_argument('--flat', action='store_true',
                        help='将所有文件直接放入 dst_root，不再保持 images/image/labels 子目录结构')

    args = parser.parse_args()

    split_dataset(
        src_root=args.src_root,
        dst_root=args.dst_root,
        txt_path=args.txt,
        visible_ext=args.visible_ext,
        infrared_ext=args.infrared_ext,
        label_ext=args.label_ext,
        action=args.action,
        keep_structure=not args.flat
    )

if __name__ == '__main__':
    main()