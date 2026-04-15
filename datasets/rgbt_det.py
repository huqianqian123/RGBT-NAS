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
        if self.augment:
            # 可见光增强
            self.visible_transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((self.img_size, self.img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            
            # 红外增强（无颜色抖动）
            infrared_augments = [
                transforms.ToPILImage(),
                transforms.Resize((self.img_size, self.img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            ]
            
            if self.ir_gaussian_blur:
                infrared_augments.append(
                    transforms.RandomApply([
                        transforms.GaussianBlur(kernel_size=5, sigma=(0.5, 1.5))
                    ], p=0.5)
                )
            
            if self.ir_normalize_method == 'symmetric':
                normalize = transforms.Normalize(mean=[0.5], std=[0.5])
            elif self.ir_normalize_method == 'minmax':
                normalize = transforms.Lambda(lambda x: x)
            elif self.ir_normalize_method == 'zscore':
                normalize = transforms.Normalize(mean=[0.35], std=[0.25])
            else:
                raise ValueError(f"Unknown normalize method: {self.ir_normalize_method}")
            
            infrared_augments.extend([transforms.ToTensor(), normalize])
            self.infrared_transform = transforms.Compose(infrared_augments)
        else:
            # 验证/测试时的变换
            self.visible_transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            
            if self.ir_normalize_method == 'symmetric':
                normalize = transforms.Normalize(mean=[0.5], std=[0.5])
            elif self.ir_normalize_method == 'minmax':
                normalize = transforms.Lambda(lambda x: x)
            elif self.ir_normalize_method == 'zscore':
                normalize = transforms.Normalize(mean=[0.35], std=[0.25])
            else:
                raise ValueError(f"Unknown normalize method: {self.ir_normalize_method}")
            
            self.infrared_transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ToTensor(),
                normalize
            ])
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, index):
        """
        获取单个样本，返回 Ultralytics 要求的字典格式
        参考 YOLODataset.__getitem__ 和 Format transform
        """
        label_info = self.labels[index]
        im_file = label_info['im_file']
        
        # ===== 加载可见光图像 =====
        visible_img = cv2.imread(im_file)
        if visible_img is None:
            raise ValueError(f"Failed to load visible image: {im_file}")
        visible_img = cv2.cvtColor(visible_img, cv2.COLOR_BGR2RGB)
        
        # ===== 加载红外图像 =====
        if self.use_scheme == 'A':
            infrared_path = im_file.replace('/visible/', '/infrared/')
        else:
            infrared_path = im_file.replace('visible_', 'infrared_')
        
        if not os.path.exists(infrared_path):
            LOGGER.warning(f"Infrared image not found: {infrared_path}")
            infrared_img = visible_img.copy()
        else:
            infrared_img = cv2.imread(infrared_path)
            if infrared_img is None:
                raise ValueError(f"Failed to load infrared image: {infrared_path}")
            infrared_img = cv2.cvtColor(infrared_img, cv2.COLOR_BGR2RGB)
        
        # ===== 应用预处理 =====
        visible_img = self.visible_transform(visible_img)
        infrared_img = self.infrared_transform(infrared_img)
        
        # ===== 构建返回字典（Ultralytics 格式）=====
        # 注意：batch_idx 在 collate_fn 中添加
        result = {
            'img': visible_img,           # (3, H, W) - 可见光图像
            'ir_img': infrared_img,       # (3, H, W) - 红外图像
            'cls': torch.from_numpy(label_info['cls']).long(),      # [N, 1]
            'bboxes': torch.from_numpy(label_info['bboxes']).float(),  # [N, 4]
            'batch_idx': torch.tensor([0]),  # 占位，collate_fn 会修正
            'im_file': im_file,
            'shape': torch.tensor(label_info['shape'])
        }
        
        return result


def collate_fn(batch):
    """
    自定义 collate 函数（参考 YOLODataset.collate_fn）
    将多个样本合并为批次，添加正确的 batch_idx
    """
    # 提取各个字段
    imgs = [b['img'] for b in batch]
    ir_imgs = [b['ir_img'] for b in batch]
    cls_list = [b['cls'] for b in batch]
    bboxes_list = [b['bboxes'] for b in batch]
    
    # 堆叠图像
    imgs = torch.stack(imgs, 0)
    ir_imgs = torch.stack(ir_imgs, 0)
    
    # 合并标签并添加 batch_idx
    batch_idx_list = []
    cls_merged = []
    bboxes_merged = []
    
    for i, (cls, bboxes) in enumerate(zip(cls_list, bboxes_list)):
        n = len(cls)
        if n > 0:
            batch_idx_list.append(torch.full((n, 1), i, dtype=torch.long))
            cls_merged.append(cls)
            bboxes_merged.append(bboxes)
    
    if len(batch_idx_list) > 0:
        batch_idx = torch.cat(batch_idx_list, 0)
        cls = torch.cat(cls_merged, 0)
        bboxes = torch.cat(bboxes_merged, 0)
    else:
        batch_idx = torch.zeros(0, 1, dtype=torch.long)
        cls = torch.zeros(0, 1, dtype=torch.long)
        bboxes = torch.zeros(0, 4, dtype=torch.float32)
    
    # 返回字典格式（与 YOLODataset 一致）
    return {
        'img': imgs,
        'ir_img': ir_imgs,
        'batch_idx': batch_idx.view(-1),  # [N]
        'cls': cls.view(-1, 1),           # [N, 1]
        'bboxes': bboxes                   # [N, 4]
    }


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
    sample = train_dataset[0]
    print(f"\nSample keys: {sample.keys()}")
    print(f"Visible img shape: {sample['img'].shape}")
    print(f"Infrared img shape: {sample['ir_img'].shape}")
    print(f"Cls shape: {sample['cls'].shape}")
    print(f"Bboxes shape: {sample['bboxes'].shape}")
    
    # 测试 DataLoader
    from torch.utils.data import DataLoader
    loader = DataLoader(train_dataset, batch_size=4, collate_fn=collate_fn)
    batch = next(iter(loader))
    
    print(f"\nBatch keys: {batch.keys()}")
    print(f"Batch img shape: {batch['img'].shape}")
    print(f"Batch ir_img shape: {batch['ir_img'].shape}")
    print(f"Batch batch_idx shape: {batch['batch_idx'].shape}")
    print(f"Batch cls shape: {batch['cls'].shape}")
    print(f"Batch bboxes shape: {batch['bboxes'].shape}")
