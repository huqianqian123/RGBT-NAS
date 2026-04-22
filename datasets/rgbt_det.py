"""
红外可见光多模态目标检测数据集
参考 Ultralytics YOLODataset 实现，直接返回字典格式
"""
import torch
from torch.utils.data import Dataset
import os
import cv2
import numpy as np
from pathlib import Path
from multiprocessing.pool import ThreadPool
import torchvision.transforms as transforms
from PIL import Image

from ultralytics.utils import LOGGER, TQDM


class RGBTDataset(Dataset):
    """
    RGB-T 双模态目标检测数据集
    直接返回 Ultralytics 要求的字典格式，无需额外转换
    """
    
    CACHE_VERSION = "1.0.0"

    def __init__(self, data_dir, split='train', img_size=640, use_scheme='A', 
                 augment=True, ir_gaussian_blur=False, ir_normalize_method='symmetric',
                 cache=False, workers=4):
        """
        Args:
            data_dir: 数据集根目录
            split: 'train' 或 'val'
            img_size: 图像尺寸
            use_scheme: 'A' 或 'B'，目录结构方案
            augment: 是否启用数据增强
            ir_gaussian_blur: 是否对红外图像应用高斯滤波
            ir_normalize_method: 红外归一化方法 ('symmetric', 'minmax', 'zscore')
            cache: 是否启用缓存
            workers: 数据加载线程数
        """
        super().__init__()
        self.data_dir = Path(data_dir)
        self.split = split
        self.img_size = img_size
        self.use_scheme = use_scheme
        self.augment = augment and (split == 'train')
        self.ir_gaussian_blur = ir_gaussian_blur
        self.ir_normalize_method = ir_normalize_method
        self.cache = cache
        self.workers = workers
        
        # 类别映射
        self.classes = ["person"]
        self.num_classes = len(self.classes)
        
        # 加载数据集（参考 YOLODataset.get_labels）
        self.labels = self._get_labels()
        
        # 定义图像预处理变换
        self._setup_transforms()
    
    def _get_labels(self):
        """
        加载并验证数据集标签（参考 YOLODataset.get_labels）
        返回: list[dict] - 每个元素包含 im_file, shape, cls, bboxes 等信息
        """
        # 获取图像文件列表
        im_files = self._get_image_files()
        
        if not im_files:
            raise FileNotFoundError(f"No images found in {self.data_dir / self.split}")
        
        # 生成标签文件路径
        label_files = self._img2label_paths(im_files)
        
        # 尝试加载缓存
        cache_path = self._get_cache_path()
        if self.cache:
            try:
                cache = self._load_cache(cache_path)
                if cache['version'] == self.CACHE_VERSION:
                    LOGGER.info(f"Loading dataset from cache: {cache_path}")
                    return cache['labels']
            except Exception as e:
                LOGGER.warning(f"Cache loading failed: {e}, rebuilding...")
        
        # 扫描并验证数据集
        LOGGER.info(f"Scanning dataset: {self.data_dir / self.split}...")
        labels = self._scan_and_verify(im_files, label_files)
        
        # 保存缓存
        if self.cache and labels:
            self._save_cache(cache_path, labels)
        
        if not labels:
            raise RuntimeError(f"No valid labels found in {self.data_dir / self.split}")
        
        LOGGER.info(f"Dataset loaded: {len(labels)} images")
        return labels
    
    def _get_image_files(self):
        """获取可见光图像文件列表"""
        if self.use_scheme == 'A':
            image_dir = self.data_dir / 'visible' / self.split
        else:
            image_dir = self.data_dir / 'images' / f'visible_{self.split}'
        
        if not image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {image_dir}")
        
        IMG_FORMATS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
        im_files = []
        for f in sorted(image_dir.iterdir()):
            if f.suffix.lower() in IMG_FORMATS:
                im_files.append(str(f))
        
        return im_files
    
    def _img2label_paths(self, im_files):
        """根据图像路径生成标签路径"""
        label_files = []
        for im_file in im_files:
            im_path = Path(im_file)
            
            if self.use_scheme == 'A':
                label_dir = self.data_dir / 'labels' / self.split
                if not label_dir.exists():
                    label_dir = self.data_dir / 'labelrgb' / self.split
            else:
                label_dir = self.data_dir / 'labels' / self.split
            
            label_file = label_dir / (im_path.stem + '.txt')
            label_files.append(str(label_file))
        
        return label_files
    
    def _scan_and_verify(self, im_files, label_files):
        """
        扫描并验证图像和标签（参考 YOLODataset.cache_labels）
        返回: list[dict] - 标准化的标签信息
        """
        nm, nf, ne, nc = 0, 0, 0, 0  # missing, found, empty, corrupt
        
        def verify_single(im_file, label_file):
            """验证单个样本"""
            nonlocal  nm, nf, ne, nc
            try:
                # 检查图像
                if not Path(im_file).exists():
                    return None, 'missing_image'
                
                # 读取图像获取形状
                img = cv2.imread(im_file)
                if img is None:
                    return None, 'corrupt_image'
                
                h, w = img.shape[:2]
                
                # 读取标签（YOLO 格式）
                labels = []
                if Path(label_file).exists():
                    with open(label_file, 'r') as f:
                        for line in f.readlines():
                            parts = line.strip().split()
                            if len(parts) == 5:
                                cls, x_c, y_c, bw, bh = map(float, parts)
                                # 验证标注有效性
                                if 0 <= cls < self.num_classes and 0 <= x_c <= 1 and 0 <= y_c <= 1 and bw > 0 and bh > 0:
                                    labels.append([cls, x_c, y_c, bw, bh])
                
                if len(labels) == 0:
                    ne += 1
                    # 返回空标签但保留图像信息
                    return {
                        'im_file': im_file,
                        'shape': (h, w),
                        'cls': np.zeros((0, 1), dtype=np.float32),
                        'bboxes': np.zeros((0, 4), dtype=np.float32),
                        'normalized': True,
                        'bbox_format': 'xywh'
                    }, 'empty_labels'
                
                nf += 1
                labels_array = np.array(labels, dtype=np.float32)
                
                return {
                    'im_file': im_file,
                    'shape': (h, w),
                    'cls': labels_array[:, 0:1],  # [N, 1]
                    'bboxes': labels_array[:, 1:],  # [N, 4] (x, y, w, h)
                    'normalized': True,
                    'bbox_format': 'xywh'
                }, 'found'
                
            except Exception as e:
                nc += 1
                LOGGER.warning(f"Error verifying {im_file}: {e}")
                return None, f'error: {str(e)}'
        
        # 多线程验证
        valid_labels = []
        with ThreadPool(self.workers) as pool:
            results_iter = pool.imap(
                lambda args: verify_single(*args),
                zip(im_files, label_files)
            )
            
            for result, status in TQDM(results_iter, total=len(im_files), desc="Verifying"):
                if result is not None:
                    valid_labels.append(result)
        
        LOGGER.info(f"Verification complete: {nf} found, {nm} missing, {ne} empty, {nc} corrupt")
        return valid_labels
    
    def _get_cache_path(self):
        """获取缓存文件路径"""
        cache_dir = self.data_dir / 'cache'
        cache_dir.mkdir(exist_ok=True)
        return cache_dir / f"{self.split}_{self.use_scheme}.json"
    
    def _load_cache(self, cache_path):
        """加载缓存文件"""
        import json
        with open(cache_path, 'r') as f:
            cache = json.load(f)
        
        # 反序列化 numpy 数组
        for label in cache['labels']:
            label['cls'] = np.array(label['cls'], dtype=np.float32)
            label['bboxes'] = np.array(label['bboxes'], dtype=np.float32)
        
        return cache
    
    def _save_cache(self, cache_path, labels):
        """保存缓存文件"""
        import json
        
        # 序列化 labels（numpy -> list）
        cache_labels = []
        for label in labels:
            cache_labels.append({
                'im_file': label['im_file'],
                'shape': label['shape'],
                'cls': label['cls'].tolist(),
                'bboxes': label['bboxes'].tolist(),
                'normalized': label['normalized'],
                'bbox_format': label['bbox_format']
            })
        
        cache = {
            'version': self.CACHE_VERSION,
            'labels': cache_labels
        }
        
        with open(cache_path, 'w') as f:
            json.dump(cache, f)
        
        LOGGER.info(f"Cache saved to: {cache_path}")
    
    def _setup_transforms(self):
        """设置图像预处理变换"""
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        label_info = self.labels[index]
        im_file = label_info['im_file']

        # ===== 加载可见光图像 =====
        visible_img = cv2.imread(im_file)
        if visible_img is None:
            raise ValueError(f"Failed to load visible image: {im_file}")
        visible_img = cv2.cvtColor(visible_img, cv2.COLOR_BGR2RGB)

        # ===== 加载红外图像 =====
        if self.use_scheme == 'A':
            infrared_path = str(im_file).replace('visible', 'infrared')
        else:
            infrared_path = str(im_file).replace('visible_', 'infrared_')
        print(infrared_path)
        if not os.path.exists(infrared_path):
            print(f"Infrared image not found: {infrared_path}")
        else:
            infrared_img = cv2.imread(infrared_path)
            infrared_img = cv2.cvtColor(infrared_img, cv2.COLOR_BGR2RGB)

        # ===== 应用预处理 =====
        visible_img = self.transform(visible_img)
        infrared_img = self.transform(infrared_img)

        # ===== 组装单独的 Label 字典 =====
        label = {
            'cls': torch.from_numpy(label_info['cls']).long(),  # [N, 1]
            'bboxes': torch.from_numpy(label_info['bboxes']).float(),  # [N, 4]
            'im_file': im_file,
            'shape': torch.tensor(label_info['shape'])
        }

        # 明确拆分返回: rgb图像, ir图像, 标签字典
        return visible_img, infrared_img, label


def collate_fn(batch):
    """
    接收多个 (img, ir_img, label) 组成的列表
    返回: batched_img, batched_ir_img, batched_label
    """
    # 将列表中的元组解包
    imgs, ir_imgs, labels = zip(*batch)

    # 堆叠图像: [B, C, H, W]
    imgs = torch.stack(imgs, 0)
    ir_imgs = torch.stack(ir_imgs, 0)

    # 合并标签并添加 batch_idx
    batch_idx_list = []
    cls_merged = []
    bboxes_merged = []

    for i, label in enumerate(labels):
        cls = label['cls']
        bboxes = label['bboxes']
        n = len(cls)
        if n > 0:
            batch_idx_list.append(torch.full((n, 1), i, dtype=torch.long))
            cls_merged.append(cls)
            bboxes_merged.append(bboxes)

    # 拼接所有目标的框和类别
    if len(batch_idx_list) > 0:
        batch_idx = torch.cat(batch_idx_list, 0).view(-1)  # [Total_N]
        cls = torch.cat(cls_merged, 0).view(-1, 1)  # [Total_N, 1]
        bboxes = torch.cat(bboxes_merged, 0)  # [Total_N, 4]
    else:
        batch_idx = torch.zeros(0, dtype=torch.long)
        cls = torch.zeros(0, 1, dtype=torch.long)
        bboxes = torch.zeros(0, 4, dtype=torch.float32)

    # 构建 YOLO v8DetectionLoss 需要的 Target 字典
    batched_labels = {
        'batch_idx': batch_idx,
        'cls': cls,
        'bboxes': bboxes
    }

    return imgs, ir_imgs, batched_labels


# 测试代码
if __name__ == '__main__':
    train_dataset = RGBTDataset(
        data_dir='D:/EXPR/data/LLVIP', 
        split='train', 
        augment=True,
        cache=True
    )
    
    print(f"Dataset size: {len(train_dataset)}")
    
    # 测试单个样本
    img, ir_img, label = train_dataset[0]
    print(f"\nSample keys: {label.keys()}")
    print(f"Visible img shape: {img.shape}")
    print(f"Infrared img shape: {ir_img.shape}")
    print(f"Cls shape: {label['cls'].shape}")
    print(f"Bboxes shape: {label['bboxes'].shape}")
    
    # 测试 DataLoader
    from torch.utils.data import DataLoader
    loader = DataLoader(train_dataset, batch_size=4, collate_fn=collate_fn)
    imgs, ir_imgs, batched_labels = next(iter(loader))
    
    print(f"\nBatch keys: {batched_labels.keys()}")
    print(f"Batch img shape: {imgs.shape}")
    print(f"Batch ir_img shape: {ir_imgs.shape}")
    print(f"Batch batch_idx shape: {batched_labels['batch_idx'].shape}")
    print(f"Batch cls shape: {batched_labels['cls'].shape}")
    print(f"Batch bboxes shape: {batched_labels['bboxes'].shape}")
