"""
测试 RGB-T 数据集加载
用于验证你的数据集结构是否正确
"""

import sys
import os

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets.rgbt_det import RGBTDataset
from torch.utils.data import DataLoader


def test_dataset(data_dir='datasets/rgbt_det', split='train'):
    """测试数据集加载"""
    
    print("=" * 60)
    print("RGB-T 数据集加载测试")
    print("=" * 60)
    
    # 检查目录是否存在
    if not os.path.exists(data_dir):
        print(f"❌ 数据目录不存在：{data_dir}")
        print("请确保数据集目录结构如下:")
        print("""
datasets/rgbt_det/
├── image/              # 红外图像
│   ├── train/
│   └── val/
├── images/             # 可见光图像
│   ├── train/
│   └── val/
└── labels/             # YOLO 标注
    ├── train/
    └── val/
        """)
        return False
    
    print(f"✅ 数据目录存在：{data_dir}")
    
    # 显示目录结构
    print("\n当前目录结构:")
    for root, dirs, files in os.walk(data_dir):
        level = root.replace(data_dir, '').count(os.sep)
        indent = ' ' * 2 * level
        print(f'{indent}{os.path.basename(root)}/')
        subindent = ' ' * 2 * (level + 1)
        for file in files[:5]:  # 只显示前 5 个文件
            print(f'{subindent}{file}')
        if len(files) > 5:
            print(f'{subindent}... ({len(files) - 5} more files)')
    
    try:
        # 尝试加载数据集
        print(f"\n正在加载 {split} 数据集...")
        dataset = RGBTDataset(data_dir=data_dir, split=split, img_size=640, use_scheme='A', auto_detect_classes=True)
        
        print(f"✅ 数据集加载成功!")
        print(f"   - 样本数量：{len(dataset)}")
        print(f"   - 类别数量：{dataset.num_classes}")
        print(f"   - 类别列表：{dataset.classes}")
        
        # 测试获取一个样本
        print(f"\n测试获取第一个样本...")
        rgb_img, ir_img, targets = dataset[0]
        
        print(f"✅ 样本加载成功!")
        print(f"   - RGB 图像形状：{rgb_img.shape}")
        print(f"   - 红外图像形状：{ir_img.shape}")
        print(f"   - 目标数量：{targets.shape[0]}")
        
        if targets.shape[0] > 0:
            print(f"   - 第一个目标：class={targets[0][0]:.0f}, "
                  f"x_c={targets[0][1]:.3f}, y_c={targets[0][2]:.3f}, "
                  f"w={targets[0][3]:.3f}, h={targets[0][4]:.3f}")
        
        # 测试 DataLoader
        print(f"\n测试 DataLoader (batch_size=2)...")
        dataloader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)
        
        batch = next(iter(dataloader))
        rgb_batch, ir_batch, targets_batch = batch
        
        print(f"✅ DataLoader 测试成功!")
        print(f"   - Batch RGB 形状：{rgb_batch.shape}")
        print(f"   - Batch IR 形状：{ir_batch.shape}")
        print(f"   - Targets 形状：{targets_batch.shape}")
        
        print("\n" + "=" * 60)
        print("🎉 所有测试通过！数据集配置正确。")
        print("=" * 60)
        print("\n下一步:")
        print("1. 如果需要修改类别，编辑 datasets/rgbt_det.py 中的 classes 列表")
        print("2. 运行训练脚本:")
        print("   python main_darts_searchable_rgbt.py --datadir datasets/rgbt_det")
        print("\n或者使用 Windows 批处理:")
        print("   run_search_rgbt.bat")
        
        return True
        
    except Exception as e:
        print(f"\n❌ 测试失败：{str(e)}")
        print("\n可能的原因:")
        print("1. 图像文件路径不正确")
        print("2. 标注文件格式错误")
        print("3. 图像和标注不匹配")
        print("\n请检查:")
        print("- image/train/ 和 images/train/ 中是否有相同文件名的图像")
        print("- labels/train/ 中是否有对应的 .txt 标注文件")
        print("- 标注格式是否为 YOLO 格式 (class x_center y_center width height)")
        
        return False


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='测试 RGB-T 数据集')
    parser.add_argument('--data_dir', type=str, default='datasets/rgbt_det', 
                       help='数据集目录')
    parser.add_argument('--split', type=str, default='train', 
                       choices=['train', 'val'], 
                       help='数据集划分 (train 或 val)')
    
    args = parser.parse_args()
    
    success = test_dataset(args.data_dir, args.split)
    
    sys.exit(0 if success else 1)
