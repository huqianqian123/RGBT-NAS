
from ultralytics.data import build_dataloader, build_yolo_dataset
from ultralytics.cfg import get_cfg
from ultralytics.utils import DEFAULT_CFG
from ultralytics.data.utils import check_det_dataset
from pathlib import Path
import glob

def delete_npy_cache(root_dir="D:/EXPR/data/LLVIP"):
    """删除所有 .npy 缓存文件"""
    npy_files = glob.glob(f"{root_dir}\\**\\*.npy", recursive=True)
    if npy_files:
        print(f"🗑️  找到 {len(npy_files)} 个 .npy 缓存文件，正在删除...")
        for f in npy_files:
            try:
                Path(f).unlink()
            except Exception as e:
                print(f"  ⚠️  删除失败: {f} - {e}")
        print("✅ 所有 .npy 缓存已删除")
    else:
        print("✅ 未找到 .npy 缓存文件")

def _setup_train_loader(data_cfg, args=None):
    """
    设置 RGBT 双模态训练数据加载器
    
    Args:
        data_cfg: 数据集 YAML 配置文件路径
        args: 配置参数
    
    Returns:
        DataLoader: PyTorch 数据加载器
    """
    # 🔑 第一步：删除旧缓存
    delete_npy_cache()
    
    data_info = check_det_dataset(data_cfg)
    train_path = data_info['train']

    cfg = get_cfg(cfg=DEFAULT_CFG)
    
    # 🔑 关键修复：设置 channels=6，告诉 YOLO 这是 6 通道图像
    cfg.channels = 6
    cfg.imgsz = 640
    
    stride = 32
    
    # 修改 data_info，添加 channels 信息
    data_info['channels'] = 6

    dataset = build_yolo_dataset(cfg, train_path, 32, data_info, mode='train', rect=False, stride=stride)

    loader_result = build_dataloader(dataset, 32, workers=4, shuffle=True, rank=-1)
    return loader_result

if __name__ == '__main__':
    delete_npy_cache("D:/EXPR/data/LLVIP")
    # print("=" * 80)
    # print("测试 RGBT 双模态数据集（基于 BaseDataset.load_image 修改）")
    # print("=" * 80)
    #
    # loader_result = _setup_train_loader("LLVIP.yaml", None)
    #
    # print(f"\n✅ 数据集创建成功")
    # print(f"   - 总样本数: {len(loader_result.dataset)}")
    # print(f"   - Channels: {loader_result.dataset.channels}")
    #
    # # 加载第一个 batch
    # for i, batch in enumerate(loader_result):
    #     if i >= 1:
    #         break
    #
    #     print(f"\n{'='*80}")
    #     print(f"Batch {i} 详细信息")
    #     print(f"{'='*80}")
    #
    #     if isinstance(batch, dict):
    #         # 图像信息
    #         if 'img' in batch:
    #             img = batch['img']
    #             print(f"\n🖼️  图像 (img):")
    #             print(f"   - 形状: {img.shape}")
    #             print(f"   - 预期: [B, 6, H, W]（6 通道 = RGB 3 + NIR 3）")
    #
    #             if img.shape[1] == 6:
    #                 print(f"   ✅ 正确！检测到 6 通道双模态图像")
    #
    #                 # 拆分显示 RGB 和 NIR
    #                 rgb_part = img[:, :3, :, :]
    #                 nir_part = img[:, 3:, :, :]
    #                 print(f"\n   📊 RGB 部分:")
    #                 print(f"      - 形状: {rgb_part.shape}")
    #                 print(f"      - 范围: [{rgb_part.min():.3f}, {rgb_part.max():.3f}]")
    #
    #                 print(f"\n   📊 NIR 部分:")
    #                 print(f"      - 形状: {nir_part.shape}")
    #                 print(f"      - 范围: [{nir_part.min():.3f}, {nir_part.max():.3f}]")
    #             else:
    #                 print(f"   ❌ 错误！期望 6 通道，实际 {img.shape[1]} 通道")
    #
    #         # 标签信息
    #         if 'bboxes' in batch:
    #             bboxes = batch['bboxes']
    #             print(f"\n📍 边界框 (bboxes):")
    #             print(f"   - 形状: {bboxes.shape}")
    #
    #         if 'cls' in batch:
    #             cls = batch['cls']
    #             print(f"\n🎯 类别 (cls):")
    #             print(f"   - 形状: {cls.shape}")
    #
    #     print(f"\n{'='*80}")
    #     if 'img' in batch and batch['img'].shape[1] == 6:
    #         print("✅ 双模态加载成功！可以开始训练")
    #     else:
    #         print("❌ 双模态加载失败")
    #     print(f"{'='*80}\n")
    #     break

