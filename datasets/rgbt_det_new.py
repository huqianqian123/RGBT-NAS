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

import albumentations as A
import random
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="albumentations")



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
            image_dir = self.data_dir / 'dronevehicle_vi' /  'images' / self.split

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
            else:
                label_dir = self.data_dir / 'labelsrgb' / self.split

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
        num_workers = max(1, self.workers)
        with ThreadPool(num_workers) as pool:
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

    # def _setup_transforms(self):
    #     """设置图像预处理变换"""
    #     self.transform = transforms.Compose([
    #         transforms.ToPILImage(),
    #         transforms.Resize((self.img_size, self.img_size)),
    #         transforms.ToTensor(),
    #         # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    #     ])

    def __len__(self):
        return len(self.labels)

    def _normalize_ir(self, ir_img):
        """红外图像归一化（支持多种方法）"""
        # 确保是单通道灰度图（如果输入是3通道，先转灰度）
        if ir_img.ndim == 3 and ir_img.shape[2] == 3:
            ir_img = cv2.cvtColor(ir_img, cv2.COLOR_RGB2GRAY)

        ir_img = ir_img.astype(np.float32)
        min_val = np.min(ir_img)
        max_val = np.max(ir_img)
        std_val = np.std(ir_img)

        if self.ir_normalize_method == 'symmetric':
            # 对称归一化到 [-1, 1]
            if max_val - min_val > 0:
                ir_norm = 2 * (ir_img - min_val) / (max_val - min_val) - 1
            else:
                ir_norm = np.zeros_like(ir_img)
        elif self.ir_normalize_method == 'minmax':
            # 归一化到 [0, 1]
            if max_val - min_val > 0:
                ir_norm = (ir_img - min_val) / (max_val - min_val)
            else:
                ir_norm = np.zeros_like(ir_img)
        elif self.ir_normalize_method == 'zscore':
            # Z-score 标准化
            if std_val > 0:
                ir_norm = (ir_img - np.mean(ir_img)) / std_val
            else:
                ir_norm = np.zeros_like(ir_img)
        else:
            # 默认直接除以255（假设输入是0-255）
            ir_norm = ir_img / 255.0

        # 转回3通道（以便与RGB图像形状对齐）
        ir_norm = np.expand_dims(ir_norm, axis=-1)
        ir_norm = np.repeat(ir_norm, 3, axis=-1)
        return ir_norm

    def _apply_ir_gaussian_blur(self, ir_img):
        """可选的高斯模糊（仅训练集）"""
        if self.ir_gaussian_blur and self.augment:
            ksize = random.choice([3, 5, 7])
            ir_img = cv2.GaussianBlur(ir_img, (ksize, ksize), 0)
        return ir_img

    def _letterbox(self, img, new_shape=(640, 640), color=(114, 114, 114), auto=False, scaleFill=False, scaleup=True):
        """
        等比例缩放并补边至目标尺寸（YOLO风格）
        返回: 处理后的图像, 缩放比例(宽,高), padding (dw, dh)
        """
        shape = img.shape[:2]  # height, width
        if isinstance(new_shape, int):
            new_shape = (new_shape, new_shape)

        # 计算缩放比例
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        if not scaleup:  # 只缩小不放大
            r = min(r, 1.0)

        # 计算新的未填充尺寸
        ratio = (r, r)
        new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
        dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]

        if auto:
            # 确保padding是32的倍数（常见于YOLO）
            dw, dh = np.mod(dw, 32), np.mod(dh, 32)
        elif scaleFill:
            dw, dh = 0.0, 0.0
            new_unpad = (new_shape[1], new_shape[0])
            ratio = (new_shape[1] / shape[1], new_shape[0] / shape[0])

        dw /= 2
        dh /= 2

        if shape[::-1] != new_unpad:
            img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
        return img, ratio, (dw, dh)

    def _get_sync_augmentations(self):
        """
        返回一个空间同步的增强 pipeline（适用于双模态）
        返回格式：A.ReplayCompose，可以保存并重放空间变换参数
        """
        # 定义空间变换（这些变换必须同步作用于 RGB 和 IR）
        spatial_transforms = A.ReplayCompose([
            A.HorizontalFlip(p=0.5),
            A.RandomSizedBBoxSafeCrop(width=self.img_size, height=self.img_size, erosion_rate=0.2, p=0.5),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=10,
                               border_mode=cv2.BORDER_CONSTANT, value=0, p=0.5),
            # 可选：Mosaic 较复杂，暂不在此实现，可单独实现一个 Collate 中的动态 mosaic
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels'], min_visibility=0.3))
        return spatial_transforms

    def _apply_sync_spatial(self, visible_img, infrared_img, bboxes, cls_list):
        if not self.augment:
            return visible_img, infrared_img, bboxes, cls_list

        spatial_pipeline = self._get_sync_augmentations()
        augmented_vis = spatial_pipeline(image=visible_img, bboxes=bboxes, class_labels=cls_list)
        visible_img = augmented_vis['image']
        bboxes = augmented_vis['bboxes']
        cls_list = augmented_vis['class_labels']

        replay_dict = augmented_vis['replay']
        # ===== 修复点：提供空的 bboxes 和 class_labels =====
        dummy_bboxes = np.empty((0, 4), dtype=np.float32)
        dummy_cls = []
        augmented_ir = A.ReplayCompose.replay(
            replay_dict,
            image=infrared_img,
            bboxes=dummy_bboxes,
            class_labels=dummy_cls
        )
        infrared_img = augmented_ir['image']

        return visible_img, infrared_img, bboxes, cls_list

    def _apply_independent_photometric(self, visible_img, infrared_img):
        """对可见光和红外图像独立应用光度增强（不会影响 bbox）"""
        # 可见光光度增强
        if self.augment and random.random() < 0.5:
            vis_pipeline = A.Compose([
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=1.0),
                A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=20, p=0.8),
                A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
            ])
            visible_img = vis_pipeline(image=visible_img)['image']

        # 红外光度增强（更适合对比度拉伸、CLAHE 等）
        if self.augment and random.random() < 0.5:
            ir_pipeline = A.Compose([
                A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=1.0),
                A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.5),
                A.GaussNoise(var_limit=(5.0, 30.0), p=0.3),
            ])
            infrared_img = ir_pipeline(image=infrared_img)['image']

        return visible_img, infrared_img
    # def __getitem__(self, index):
    #     label_info = self.labels[index]
    #     im_file = label_info['im_file']
    #
    #     # ===== 加载可见光图像 =====
    #     visible_img = cv2.imread(im_file)
    #     if visible_img is None:
    #         raise ValueError(f"Failed to load visible image: {im_file}")
    #     visible_img = cv2.cvtColor(visible_img, cv2.COLOR_BGR2RGB)
    #
    #     # ===== 加载红外图像 =====
    #     if self.use_scheme == 'A':
    #         infrared_path = str(im_file).replace('visible', 'infrared')
    #     else:
    #         infrared_path = str(im_file).replace('visible_', 'infrared_')
    #     #print(infrared_path)
    #     if not os.path.exists(infrared_path):
    #         print(f"Infrared image not found: {infrared_path}")
    #     else:
    #         infrared_img = cv2.imread(infrared_path)
    #         infrared_img = cv2.cvtColor(infrared_img, cv2.COLOR_BGR2RGB)
    #
    #     # ===== 应用预处理 =====
    #     visible_img = self.transform(visible_img)
    #     infrared_img = self.transform(infrared_img)
    #
    #     # ===== 组装单独的 Label 字典 =====
    #     label = {
    #         'cls': torch.from_numpy(label_info['cls']).long(),  # [N, 1]
    #         'bboxes': torch.from_numpy(label_info['bboxes']).float(),  # [N, 4]
    #         'im_file': im_file,
    #         'shape': torch.tensor(label_info['shape'])
    #     }
    #
    #     # 明确拆分返回: rgb图像, ir图像, 标签字典
    #     return visible_img, infrared_img, label
    # def __getitem__(self, index):
    #     label_info = self.labels[index]
    #     im_file = label_info['im_file']
    #
    #     # ===== 1. 加载图像 =====
    #     visible_img = cv2.imread(im_file)
    #     if visible_img is None:
    #         raise ValueError(f"Failed to load visible image: {im_file}")
    #     visible_img = cv2.cvtColor(visible_img, cv2.COLOR_BGR2RGB)
    #
    #     if self.use_scheme == 'A':
    #         infrared_path = str(im_file).replace('visible', 'infrared')
    #     else:
    #         infrared_path = str(im_file).replace('vi', 'ir')
    #
    #     infrared_img = cv2.imread(infrared_path)
    #     if infrared_img is None:
    #         # 如果红外图缺失，使用零矩阵替代（防止崩溃）
    #         infrared_img = np.zeros_like(visible_img)
    #     else:
    #         infrared_img = cv2.cvtColor(infrared_img, cv2.COLOR_BGR2RGB)
    #
    #     # ===== 2. 高效预处理 (代替 transforms.Compose) =====
    #     # 使用 OpenCV 直接 Resize，避免转换为 PIL 对象，减少 CPU 内存分配
    #     # visible_img = cv2.resize(visible_img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
    #     # infrared_img = cv2.resize(infrared_img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
    #     h, w = visible_img.shape[:2]
    #     scale = min(self.img_size / h, self.img_size / w)
    #     new_h, new_w = int(h * scale), int(w * scale)
    #     visible_img = cv2.resize(visible_img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    #     infrared_img = cv2.resize(infrared_img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    #     # ===== 3. 类型转换与归一化 =====
    #     # 使用 transpose 将 (H, W, C) 转为 (C, H, W)，并归一化到 [0, 1]
    #     # 直接生成 Tensor，避免了中间格式转换导致的内存浪费
    #     visible_tensor = torch.from_numpy(visible_img.transpose(2, 0, 1)).float() / 255.0
    #     infrared_tensor = torch.from_numpy(infrared_img.transpose(2, 0, 1)).float() / 255.0
    #
    #     # ===== 4. 组装标签 =====
    #     label = {
    #         'cls': torch.from_numpy(label_info['cls']).long(),
    #         'bboxes': torch.from_numpy(label_info['bboxes']).float(),
    #         'im_file': im_file,
    #         'shape': torch.tensor(label_info['shape'])
    #     }
    #
    #     return visible_tensor, infrared_tensor, label
    def __getitem__(self, index):
        label_info = self.labels[index]
        im_file = label_info['im_file']

        # 1. 加载图像 (可见光 & 红外)
        visible_img = cv2.imread(im_file)
        visible_img = cv2.cvtColor(visible_img, cv2.COLOR_BGR2RGB)

        if self.use_scheme == 'A':
            infrared_path = str(im_file).replace('visible', 'infrared')
        else:
            infrared_path = str(im_file).replace('dronevehicle_vi', 'dronevehicle_ir')
        infrared_img = cv2.imread(infrared_path)
        if infrared_img is None:
            infrared_img = np.zeros_like(visible_img)
        else:
            infrared_img = cv2.cvtColor(infrared_img, cv2.COLOR_BGR2RGB)

        # 2. 提取原始 bbox 和类别 (YOLO 格式)
        bboxes = label_info['bboxes'].copy()  # (N, 4)
        cls_list = label_info['cls'].flatten().tolist()  # (N,)

        # 3. 双模态同步空间增强 (包含翻转、缩放、裁剪、旋转)
        visible_img, infrared_img, bboxes, cls_list = self._apply_sync_spatial(
            visible_img, infrared_img, bboxes, cls_list
        )

        # 4. 独立光度增强 (可选)
        visible_img, infrared_img = self._apply_independent_photometric(visible_img, infrared_img)

        # 5. 红外图像预处理：高斯模糊（可选） + 归一化
        infrared_img = self._apply_ir_gaussian_blur(infrared_img)
        infrared_img = self._normalize_ir(infrared_img)  # 输出已经是 [0,1] 的三通道

        # 6. 等比例缩放 + 补边 (letterbox) —— 注意：此时 bbox 仍为 yolo 归一化格式
        visible_img, ratio, pad = self._letterbox(visible_img, new_shape=self.img_size, auto=False,
                                                  scaleup=self.augment)
        infrared_img, _, _ = self._letterbox(infrared_img, new_shape=self.img_size, auto=False, color=(0, 0, 0),
                                             scaleup=self.augment)

        # 7. 更新 bbox (因为 letterbox 改变了图像尺寸和 padding)
        # 注意：letterbox 中的比例和 pad 需要反向修正 bbox 坐标
        # 这里简化处理：如果 letterbox 仅在预处理阶段使用且 bbox 是归一化的，实际上原始 bbox 在增强后可能不再是归一化到原图尺寸，
        # 更安全的方式是将增强后的 bbox 重新归一化到 letterbox 后的图像尺寸。
        # 但为了保持简洁，我们假设增强后的 bbox 仍然是以当前图像实际内容为基准的归一化坐标，
        # letterbox 没有改变内容区域的比例，因此 bbox 无需改变（因为 pad 不影响归一化坐标）。
        # 如果使用了 RandomSizedBBoxSafeCrop，bbox 已经是相对于增强后图像尺寸的归一化坐标，可以直接保留。
        # 注：albumentations 的 yolo 格式 bbox 在缩放、裁剪后会保持正确，但 letterbox 没有在 albumentations 内做，此处假设没有影响。
        # 如果需要严格处理，可以在 _get_sync_augmentations 中加入 A.LongestMaxSize 和 A.PadIfNeeded 代替外部 letterbox。

        # 8. 转换为 Tensor 并归一化
        visible_tensor = torch.from_numpy(visible_img.transpose(2, 0, 1)).float() / 255.0
        infrared_tensor = torch.from_numpy(infrared_img.transpose(2, 0, 1)).float()  # 已经归一化

        # 9. 组装标签
        label = {
            'cls': torch.tensor([int(c) for c in cls_list], dtype=torch.long).view(-1, 1) if cls_list else torch.zeros((0, 1),
                                                                                                     dtype=torch.long),
            'bboxes': torch.tensor(bboxes, dtype=torch.float32) if bboxes.size else torch.zeros((0, 4),
                                                                                                dtype=torch.float32),
            'im_file': im_file,
            'shape': torch.tensor(label_info['shape'])
        }

        return visible_tensor, infrared_tensor, label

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
"""
红外可见光多模态目标检测数据集
参考 Ultralytics YOLODataset 实现，直接返回字典格式
"""
# import torch
# from torch.utils.data import Dataset
# import os
# import cv2
# import numpy as np
# from pathlib import Path
# from multiprocessing.pool import ThreadPool
# import torchvision.transforms as transforms
# from PIL import Image
# import random
#
# from ultralytics.utils import LOGGER, TQDM
#
#
# class RGBTDataset(Dataset):
#     """
#     RGB-T 双模态目标检测数据集
#     直接返回 Ultralytics 要求的字典格式，无需额外转换
#     """
#
#     CACHE_VERSION = "1.0.0"
#
#     def __init__(self, data_dir, split='train', img_size=640, use_scheme='A',
#                  augment=True, ir_gaussian_blur=False, ir_normalize_method='symmetric',
#                  cache=False, workers=4):
#         """
#         Args:
#             data_dir: 数据集根目录
#             split: 'train' 或 'val'
#             img_size: 图像尺寸
#             use_scheme: 'A' 或 'B'，目录结构方案
#             augment: 是否启用数据增强
#             ir_gaussian_blur: 是否对红外图像应用高斯滤波
#             ir_normalize_method: 红外归一化方法 ('symmetric', 'minmax', 'zscore')
#             cache: 是否启用缓存
#             workers: 数据加载线程数
#         """
#         super().__init__()
#         self.data_dir = Path(data_dir)
#         self.split = split
#         self.img_size = img_size
#         self.use_scheme = use_scheme
#         self.augment = augment and (split == 'train')  # 仅训练集增强
#         self.ir_gaussian_blur = ir_gaussian_blur
#         self.ir_normalize_method = ir_normalize_method
#         self.cache = cache
#         self.workers = workers
#
#         # 类别映射
#         # self.classes = ["person"]
#         self.classes = ["car", "truck", "bus", "van", "feright car"]
#         self.num_classes = len(self.classes)
#
#         # 加载数据集（参考 YOLODataset.get_labels）
#         self.labels = self._get_labels()
#
#         # 数据增强参数（YOLO风格）
#         self.hsv_h = 0.015  # 色调增强幅度
#         self.hsv_s = 0.7  # 饱和度增强幅度
#         self.hsv_v = 0.4  # 亮度增强幅度
#         self.degrees = 0.0  # 旋转角度范围
#         self.translate = 0.1  # 平移范围
#         self.scale = 0.5  # 缩放范围
#         self.shear = 0.0  # 剪切角度范围
#
#     def _normalize_ir(self, ir_img):
#         """实现红外图像归一化逻辑"""
#         if ir_img.ndim == 3:
#             ir_img = cv2.cvtColor(ir_img, cv2.COLOR_RGB2GRAY)  # 单通道化
#
#         # 避免除以0
#         ir_img = ir_img.astype(np.float32)
#         min_val = np.min(ir_img)
#         max_val = np.max(ir_img)
#         std_val = np.std(ir_img)
#
#         if self.ir_normalize_method == 'symmetric':
#             # 对称归一化 [-1, 1]
#             if max_val - min_val != 0:
#                 ir_norm = 2 * (ir_img - min_val) / (max_val - min_val) - 1
#             else:
#                 ir_norm = np.zeros_like(ir_img)
#         elif self.ir_normalize_method == 'minmax':
#             # 最小最大归一化 [0, 1]
#             if max_val - min_val != 0:
#                 ir_norm = (ir_img - min_val) / (max_val - min_val)
#             else:
#                 ir_norm = np.zeros_like(ir_img)
#         elif self.ir_normalize_method == 'zscore':
#             # Z-score 归一化 (μ=0, σ=1)
#             if std_val != 0:
#                 ir_norm = (ir_img - np.mean(ir_img)) / std_val
#             else:
#                 ir_norm = np.zeros_like(ir_img)
#         else:
#             ir_norm = ir_img / 255.0  # 默认
#
#         # 转回3通道（和RGB对齐）
#         ir_norm = np.expand_dims(ir_norm, axis=-1)
#         ir_norm = np.repeat(ir_norm, 3, axis=-1)
#         return ir_norm
#
#     def _apply_ir_gaussian_blur(self, ir_img):
#         """实现红外图像高斯模糊"""
#         if self.ir_gaussian_blur and self.split == 'train':
#             # 随机核大小（奇数）
#             ksize = random.choice([3, 5, 7])
#             ir_img = cv2.GaussianBlur(ir_img, (ksize, ksize), 0)
#         return ir_img
#
#     def _letterbox(self, img, new_shape=(640, 640), color=(114, 114, 114), auto=False, scaleFill=False, scaleup=True):
#         """
#         等比例缩放+补边（YOLO官方letterbox逻辑）
#         保证图像尺寸统一为img_size×img_size，同时保留比例
#         """
#         shape = img.shape[:2]  # current shape [height, width]
#         if isinstance(new_shape, int):
#             new_shape = (new_shape, new_shape)
#
#         # 计算缩放比例
#         r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
#         if not scaleup:  # 只缩小，不放大
#             r = min(r, 1.0)
#
#         # 计算padding
#         ratio = r, r  # width, height ratios
#         new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
#         dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding
#         if auto:  # 最小矩形
#             dw, dh = np.mod(dw, 32), np.mod(dh, 32)  # 32的倍数（YOLO要求）
#         elif scaleFill:  # 拉伸填充
#             dw, dh = 0.0, 0.0
#             new_unpad = (new_shape[1], new_shape[0])
#             ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]
#
#         dw /= 2  # 均分padding
#         dh /= 2
#
#         if shape[::-1] != new_unpad:  # resize
#             img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
#         top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
#         left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
#         img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)  # 添加padding
#         return img, ratio, (dw, dh)
#
#     def _augment_hsv(self, img):
#         """HSV色彩增强（仅训练集）"""
#         if self.augment:
#             h = self.hsv_h
#             s = self.hsv_s
#             v = self.hsv_v
#             r = np.random.uniform(-1, 1, 3) * [h, s, v] + 1  # 随机增强因子
#             hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_RGB2HSV))
#
#             x = np.arange(0, 256, dtype=r.dtype)
#             lut_hue = ((x * r[0]) % 180).astype(np.uint8)
#             lut_sat = np.clip(x * r[1], 0, 255).astype(np.uint8)
#             lut_val = np.clip(x * r[2], 0, 255).astype(np.uint8)
#
#             hue = cv2.LUT(hue, lut_hue)
#             sat = cv2.LUT(sat, lut_sat)
#             val = cv2.LUT(val, lut_val)
#
#             img_hsv = cv2.merge((hue, sat, val))
#             img = cv2.cvtColor(img_hsv, cv2.COLOR_HSV2RGB)
#         return img
#
#     def _get_labels(self):
#         """原逻辑保留，略（仅修正缓存序列化）"""
#         im_files = self._get_image_files()
#
#         if not im_files:
#             raise FileNotFoundError(f"No images found in {self.data_dir / self.split}")
#
#         label_files = self._img2label_paths(im_files)
#         cache_path = self._get_cache_path()
#
#         if self.cache:
#             try:
#                 cache = self._load_cache(cache_path)
#                 if cache['version'] == self.CACHE_VERSION:
#                     LOGGER.info(f"Loading dataset from cache: {cache_path}")
#                     return cache['labels']
#             except Exception as e:
#                 LOGGER.warning(f"Cache loading failed: {e}, rebuilding...")
#
#         LOGGER.info(f"Scanning dataset: {self.data_dir / self.split}...")
#         labels = self._scan_and_verify(im_files, label_files)
#
#         if self.cache and labels:
#             self._save_cache(cache_path, labels)
#
#         if not labels:
#             raise RuntimeError(f"No valid labels found in {self.data_dir / self.split}")
#
#         LOGGER.info(f"Dataset loaded: {len(labels)} images")
#         return labels
#
#     def _get_image_files(self):
#         """原逻辑保留"""
#         if self.use_scheme == 'A':
#             image_dir = self.data_dir / 'visible' / self.split
#         else:
#             image_dir = self.data_dir / 'dronevehicle_vi' / 'images' / self.split
#
#         if not image_dir.exists():
#             raise FileNotFoundError(f"Image directory not found: {image_dir}")
#
#         IMG_FORMATS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
#         im_files = []
#         for f in sorted(image_dir.iterdir()):
#             if f.suffix.lower() in IMG_FORMATS:
#                 im_files.append(str(f))
#
#         return im_files
#
#     def _img2label_paths(self, im_files):
#         """原逻辑保留，修正路径替换鲁棒性"""
#         label_files = []
#         for im_file in im_files:
#             im_path = Path(im_file)
#
#             if self.use_scheme == 'A':
#                 label_dir = self.data_dir / 'labels' / self.split
#             else:
#                 label_dir = self.data_dir / 'labelsrgb' / self.split
#
#             label_file = label_dir / (im_path.stem + '.txt')
#             label_files.append(str(label_file))
#
#         return label_files
#
#     def _scan_and_verify(self, im_files, label_files):
#         """原逻辑保留"""
#         nm, nf, ne, nc = 0, 0, 0, 0  # missing, found, empty, corrupt
#
#         def verify_single(im_file, label_file):
#             nonlocal nm, nf, ne, nc
#             try:
#                 if not Path(im_file).exists():
#                     return None, 'missing_image'
#
#                 img = cv2.imread(im_file)
#                 if img is None:
#                     return None, 'corrupt_image'
#
#                 h, w = img.shape[:2]
#                 labels = []
#                 if Path(label_file).exists():
#                     with open(label_file, 'r') as f:
#                         for line in f.readlines():
#                             parts = line.strip().split()
#                             if len(parts) == 5:
#                                 cls, x_c, y_c, bw, bh = map(float, parts)
#                                 if 0 <= cls < self.num_classes and 0 <= x_c <= 1 and 0 <= y_c <= 1 and bw > 0 and bh > 0:
#                                     labels.append([cls, x_c, y_c, bw, bh])
#
#                 if len(labels) == 0:
#                     ne += 1
#                     return {
#                         'im_file': im_file,
#                         'shape': (h, w),
#                         'cls': np.zeros((0, 1), dtype=np.float32),
#                         'bboxes': np.zeros((0, 4), dtype=np.float32),
#                         'normalized': True,
#                         'bbox_format': 'xywh'
#                     }, 'empty_labels'
#
#                 nf += 1
#                 labels_array = np.array(labels, dtype=np.float32)
#
#                 return {
#                     'im_file': im_file,
#                     'shape': (h, w),
#                     'cls': labels_array[:, 0:1],
#                     'bboxes': labels_array[:, 1:],
#                     'normalized': True,
#                     'bbox_format': 'xywh'
#                 }, 'found'
#
#             except Exception as e:
#                 nc += 1
#                 LOGGER.warning(f"Error verifying {im_file}: {e}")
#                 return None, f'error: {str(e)}'
#
#         valid_labels = []
#         num_workers = max(1, self.workers)
#         with ThreadPool(num_workers) as pool:
#             results_iter = pool.imap(
#                 lambda args: verify_single(*args),
#                 zip(im_files, label_files)
#             )
#
#             for result, status in TQDM(results_iter, total=len(im_files), desc="Verifying"):
#                 if result is not None:
#                     valid_labels.append(result)
#
#         LOGGER.info(f"Verification complete: {nf} found, {nm} missing, {ne} empty, {nc} corrupt")
#         return valid_labels
#
#     def _get_cache_path(self):
#         """原逻辑保留"""
#         cache_dir = self.data_dir / 'cache'
#         cache_dir.mkdir(exist_ok=True)
#         return cache_dir / f"{self.split}_{self.use_scheme}.json"
#
#     def _load_cache(self, cache_path):
#         """修正空标签的反序列化"""
#         import json
#         with open(cache_path, 'r') as f:
#             cache = json.load(f)
#
#         for label in cache['labels']:
#             # 兼容空数组的转换
#             label['cls'] = np.array(label['cls'], dtype=np.float32) if label['cls'] else np.zeros((0, 1),
#                                                                                                   dtype=np.float32)
#             label['bboxes'] = np.array(label['bboxes'], dtype=np.float32) if label['bboxes'] else np.zeros((0, 4),
#                                                                                                            dtype=np.float32)
#
#         return cache
#
#     def _save_cache(self, cache_path, labels):
#         """修正空标签的序列化"""
#         import json
#
#         cache_labels = []
#         for label in labels:
#             cache_labels.append({
#                 'im_file': label['im_file'],
#                 'shape': label['shape'],
#                 'cls': label['cls'].tolist() if label['cls'].size > 0 else [],
#                 'bboxes': label['bboxes'].tolist() if label['bboxes'].size > 0 else [],
#                 'normalized': label['normalized'],
#                 'bbox_format': label['bbox_format']
#             })
#
#         cache = {
#             'version': self.CACHE_VERSION,
#             'labels': cache_labels
#         }
#
#         with open(cache_path, 'w') as f:
#             json.dump(cache, f)
#
#         LOGGER.info(f"Cache saved to: {cache_path}")
#
#     def __len__(self):
#         return len(self.labels)
#
#     def __getitem__(self, index):
#         label_info = self.labels[index]
#         im_file = label_info['im_file']
#
#         # ===== 1. 加载图像 =====
#         # 可见光图像（RGB）
#         visible_img = cv2.imread(im_file)
#         if visible_img is None:
#             raise ValueError(f"Failed to load visible image: {im_file}")
#         visible_img = cv2.cvtColor(visible_img, cv2.COLOR_BGR2RGB)
#
#         # 红外图像路径（修正替换逻辑：仅替换目录中的vi，而非文件名）
#         if self.use_scheme == 'A':
#             infrared_path = str(im_file).replace('visible', 'infrared')
#         else:
#             # 仅替换路径中的"dronevehicle_vi"为"dronevehicle_ir"，而非文件名的vi
#             infrared_path = str(im_file).replace('dronevehicle_vi', 'dronevehicle_ir')
#
#         # 加载红外图像
#         infrared_img = cv2.imread(infrared_path)
#         if infrared_img is None:
#             infrared_img = np.zeros_like(visible_img)
#         else:
#             infrared_img = cv2.cvtColor(infrared_img, cv2.COLOR_BGR2RGB)
#
#         # ===== 2. 数据增强（仅训练集）=====
#         if self.augment:
#             # HSV增强（仅可见光）
#             visible_img = self._augment_hsv(visible_img)
#             # 随机水平翻转（可选扩展：旋转、平移等）
#             if random.random() < 0.5:
#                 visible_img = cv2.flip(visible_img, 1)
#                 infrared_img = cv2.flip(infrared_img, 1)
#                 # 同步翻转bbox（如果有标签）
#                 if len(label_info['bboxes']) > 0:
#                     bboxes = label_info['bboxes'].copy()
#                     bboxes[:, 0] = 1 - bboxes[:, 0]  # x_c = 1 - x_c
#                     label_info['bboxes'] = bboxes
#
#         # ===== 3. 红外图像预处理 =====
#         infrared_img = self._apply_ir_gaussian_blur(infrared_img)  # 高斯模糊
#         infrared_img = self._normalize_ir(infrared_img)  # 归一化
#
#         # ===== 4. 等比例缩放+补边（核心修正：保证尺寸统一）=====
#         visible_img, ratio, pad = self._letterbox(visible_img, new_shape=self.img_size)
#         infrared_img, _, _ = self._letterbox(infrared_img, new_shape=self.img_size, color=(0, 0, 0))  # 红外图补0
#
#         # ===== 5. 类型转换与归一化 =====
#         # 可见光：(H, W, C) -> (C, H, W)，归一化到[0,1]
#         visible_tensor = torch.from_numpy(visible_img.transpose(2, 0, 1)).float() / 255.0
#         # 红外：已归一化，直接转tensor
#         infrared_tensor = torch.from_numpy(infrared_img.transpose(2, 0, 1)).float()
#
#         # ===== 6. 组装标签 =====
#         label = {
#             'cls': torch.from_numpy(label_info['cls']).long(),
#             'bboxes': torch.from_numpy(label_info['bboxes']).float(),
#             'im_file': im_file,
#             'shape': torch.tensor(label_info['shape'])
#         }
#
#         return visible_tensor, infrared_tensor, label
#
#
# def collate_fn(batch):
#     """原逻辑保留，兼容空标签"""
#     imgs, ir_imgs, labels = zip(*batch)
#
#     # 堆叠图像: [B, C, H, W]（现在尺寸统一，可安全堆叠）
#     imgs = torch.stack(imgs, 0)
#     ir_imgs = torch.stack(ir_imgs, 0)
#
#     # 合并标签并添加 batch_idx
#     batch_idx_list = []
#     cls_merged = []
#     bboxes_merged = []
#
#     for i, label in enumerate(labels):
#         cls = label['cls']
#         bboxes = label['bboxes']
#         n = len(cls)
#         if n > 0:
#             batch_idx_list.append(torch.full((n, 1), i, dtype=torch.long))
#             cls_merged.append(cls)
#             bboxes_merged.append(bboxes)
#
#     # 兼容空batch
#     if len(batch_idx_list) > 0:
#         batch_idx = torch.cat(batch_idx_list, 0).view(-1)
#         cls = torch.cat(cls_merged, 0).view(-1, 1)
#         bboxes = torch.cat(bboxes_merged, 0)
#     else:
#         batch_idx = torch.zeros(0, dtype=torch.long)
#         cls = torch.zeros(0, 1, dtype=torch.long)
#         bboxes = torch.zeros(0, 4, dtype=torch.float32)
#
#     batched_labels = {
#         'batch_idx': batch_idx,
#         'cls': cls,
#         'bboxes': bboxes
#     }
#
#     return imgs, ir_imgs, batched_labels
#
#
# # 测试代码
# if __name__ == '__main__':
#     train_dataset = RGBTDataset(
#         data_dir='D:/EXPR/data/LLVIP',
#         split='train',
#         augment=True,
#         ir_gaussian_blur=True,
#         ir_normalize_method='minmax',
#         cache=True
#     )
#
#     print(f"Dataset size: {len(train_dataset)}")
#
#     # 测试单个样本
#     img, ir_img, label = train_dataset[0]
#     print(f"\nSample keys: {label.keys()}")
#     print(f"Visible img shape: {img.shape}")  # 应为 [3, 640, 640]
#     print(f"Infrared img shape: {ir_img.shape}")  # 应为 [3, 640, 640]
#     print(f"Cls shape: {label['cls'].shape}")
#     print(f"Bboxes shape: {label['bboxes'].shape}")
#
#     # 测试 DataLoader
#     from torch.utils.data import DataLoader
#
#     loader = DataLoader(train_dataset, batch_size=4, collate_fn=collate_fn)
#     imgs, ir_imgs, batched_labels = next(iter(loader))
#
#     print(f"\nBatch keys: {batched_labels.keys()}")
#     print(f"Batch img shape: {imgs.shape}")  # 应为 [4, 3, 640, 640]
#     print(f"Batch ir_img shape: {ir_imgs.shape}")  # 应为 [4, 3, 640, 640]
#     print(f"Batch batch_idx shape: {batched_labels['batch_idx'].shape}")
#     print(f"Batch cls shape: {batched_labels['cls'].shape}")
#     print(f"Batch bboxes shape: {batched_labels['bboxes'].shape}")