"""
快速查看数据集中的类别分布
"""

import os
import sys
from collections import defaultdict

def analyze_dataset(data_dir='datasets/rgbt_det', split='train'):
    """分析数据集类别分布"""
    
    print("=" * 70)
    print("RGB-T 数据集类别分布分析")
    print("=" * 70)
    
    # 查找标注目录
    label_dirs = [
        os.path.join(data_dir, 'labels', split),
        os.path.join(data_dir, 'labels'),
    ]
    
    label_dir = None
    for ld in label_dirs:
        if os.path.exists(ld):
            label_dir = ld
            break
    
    if label_dir is None:
        print(f"❌ 未找到标注目录：{data_dir}/labels/")
        return
    
    print(f"✅ 标注目录：{label_dir}")
    print()
    
    # 统计类别
    class_counts = defaultdict(int)
    image_counts = defaultdict(int)
    total_objects = 0
    total_images = 0
    
    for label_file in sorted(os.listdir(label_dir)):
        if not label_file.endswith('.txt'):
            continue
        
        label_path = os.path.join(label_dir, label_file)
        total_images += 1
        
        try:
            with open(label_path, 'r') as f:
                lines = f.readlines()
                classes_in_image = set()
                
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) >= 1:
                        class_id = int(float(parts[0]))
                        class_counts[class_id] += 1
                        classes_in_image.add(class_id)
                        total_objects += 1
                
                # 统计每个类别出现在多少张图像中
                for cid in classes_in_image:
                    image_counts[cid] += 1
                    
        except Exception as e:
            print(f"读取 {label_file} 时出错：{e}")
    
    # 显示结果
    if total_objects == 0:
        print("⚠️  没有找到任何标注信息")
        return
    
    sorted_classes = sorted(class_counts.keys())
    
    print(f"📊 统计结果:")
    print(f"   - 总图像数：{total_images}")
    print(f"   - 总目标数：{total_objects}")
    print(f"   - 平均每张图像目标数：{total_objects / total_images:.2f}")
    print(f"   - 类别数量：{len(sorted_classes)}")
    print()
    
    print("=" * 70)
    print(f"{'ID':<6} {'类别名称':<20} {'目标数':<10} {'占比':<10} {'图像数':<10} {'覆盖率':<10}")
    print("=" * 70)
    
    for cid in sorted_classes:
        count = class_counts[cid]
        img_count = image_counts[cid]
        percentage = (count / total_objects) * 100
        coverage = (img_count / total_images) * 100
        
        class_name = f"class_{cid}"
        
        print(f"{cid:<6} {class_name:<20} {count:<10} {percentage:>5.1f}%     {img_count:<10} {coverage:>5.1f}%")
    
    print("=" * 70)
    print()
    
    # 生成 Python 代码
    print("📝 复制以下代码到 datasets/rgbt_det.py 中:")
    print("-" * 70)
    print("self.classes = [")
    for cid in sorted_classes:
        print(f"    'class_{cid}',  # ID: {cid}, 数量：{class_counts[cid]}, 覆盖率：{image_counts[cid]/total_images*100:.1f}%")
    print("]")
    print("-" * 70)
    print()
    
    # 检查类别连续性
    if sorted_classes != list(range(len(sorted_classes))):
        print("⚠️  警告：类别 ID 不连续!")
        missing_ids = set(range(max(sorted_classes) + 1)) - set(sorted_classes)
        if missing_ids:
            print(f"   缺失的类别 ID: {sorted(missing_ids)}")
        print("   这可能会导致训练错误，请确保所有类别 ID 从 0 开始连续。")
        print()
    
    # 建议
    print("💡 建议:")
    print(f"   1. 将上面的 self.classes 列表复制到 datasets/rgbt_det.py 第 31 行")
    print(f"   2. 设置 auto_detect_classes=False 以使用手动指定的类别")
    print(f"   3. 运行训练：python main_darts_searchable_rgbt.py --num_classes {len(sorted_classes)}")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='分析 RGB-T 数据集类别分布')
    parser.add_argument('--data_dir', type=str, default='datasets/rgbt_det', 
                       help='数据集目录')
    parser.add_argument('--split', type=str, default='train', 
                       choices=['train', 'val'], 
                       help='数据集划分')
    
    args = parser.parse_args()
    
    analyze_dataset(args.data_dir, args.split)
