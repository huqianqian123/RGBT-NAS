import os

import torch
import torch.optim as op
import numpy as np
from numpy import indices
from torch.utils.data import DataLoader, random_split, Subset, DistributedSampler
import torchvision
import torchvision.transforms as transforms
from torch.utils.data.dataset import Subset
from IPython import embed

# ntu
import models.search.ntu_darts_searchable as ntu
from datasets import ntu as ntu_data

# mm_imdb
import models.search.mmimdb_darts_searchable as mmimdb
from datasets import mmimdb as mmimdb_data

# egogesture
import models.search.ego_darts_searchable as ego
from datasets import ego as ego_data
# rgbt
from datasets.rgbt_det import RGBTDataset as rgbt_data
from datasets.rgbt_det import collate_fn as rgbt_collate_fn
from models.utils import parse_opts
import models.search.rgbt_darts_searchable as rgbt
import models.search.tools as tools
from ultralytics.cfg import get_cfg
from ultralytics.data.utils import check_det_dataset
from ultralytics.utils import dist, DEFAULT_CFG
from ultralytics.data import build_dataloader,build_yolo_dataset

class MMIMDB_Searcher():
    def __init__(self, args, device, logger):
        self.args = args
        self.device = device
        self.logger = logger

        transformer_val = transforms.Compose([mmimdb_data.ToTensor()])
        transformer_tra = transforms.Compose([mmimdb_data.ToTensor()])

        dataset_training = mmimdb_data.MM_IMDB(args.datadir, transform=transformer_tra, stage='train', feat_dim=300, args=args)
        dataset_dev = mmimdb_data.MM_IMDB(args.datadir, transform=transformer_val, stage='dev', feat_dim=300, args=args)
        dataset_test = mmimdb_data.MM_IMDB(args.datadir, transform=transformer_val, stage='test', feat_dim=300, args=args)

        datasets = {'train': dataset_training, 'dev': dataset_dev, 'test': dataset_test}
        self.dataloaders = {
            x: DataLoader(datasets[x], batch_size=args.batchsize, shuffle=True, num_workers=args.num_workers,
                          drop_last=False) for x in ['train', 'dev', 'test']}
    def search(self):
        best_f1, best_genotype = mmimdb.train_darts_model(self.dataloaders, self.args, self.device, self.logger)
        return best_f1, best_genotype

class NTUSearcher():
    def __init__(self, args, device, logger):
        self.args = args
        self.device = device
        self.logger = logger

        # Handle data
        transformer_val = transforms.Compose([ntu_data.NormalizeLen(), ntu_data.ToTensor()])
        transformer_tra = transforms.Compose(
            [ntu_data.AugCrop(), ntu_data.NormalizeLen(), ntu_data.ToTensor()])

        dataset_training = ntu_data.NTU(args.datadir, transform=transformer_tra, stage='train_exp', args=args)
        dataset_dev = ntu_data.NTU(args.datadir, transform=transformer_val, stage='dev', args=args)
        dataset_test = ntu_data.NTU(args.datadir, transform=transformer_val, stage='test', args=args)

        datasets = {'train': dataset_training, 'dev': dataset_dev, 'test': dataset_test}
        self.dataloaders = {
            x: DataLoader(datasets[x], batch_size=args.batchsize, shuffle=True, num_workers=args.num_workers,
                          drop_last=False) for x in ['train', 'dev', 'test']}
    def search(self):
        # search functions that are specific to the dataset
        best_genotype = ntu.train_darts_model(self.dataloaders, self.args, self.device, self.logger)
        return best_genotype

class Ego_Searcher():
    def __init__(self, args, device, logger):
        self.args = args
        self.device = device
        self.logger = logger

        self.opt = parse_opts(self.args)

        self.dataloaders = {
            'train': ego_data.get_train_loader(self.opt, self.args),
            'dev': ego_data.get_dev_loader(self.opt, self.args),
            'test': ego_data.get_test_loader(self.opt, self.args)
        }

    def search(self):
        best_genotype = ego.train_darts_model(self.dataloaders, 
                                                    self.args, 
                                                    self.opt,
                                                    self.device, 
                                                    self.logger)
        return best_genotype

# class RGBT_Searcher():
#     def __init__(self, args, device, logger):
#         self.args = args
#         self.device = device
#         self.logger = logger
#
#         self.opt = parse_opts(self.args)
#         yaml_path = self.args.yaml_path
#         data_info = check_det_dataset(yaml_path)
#         # 加载完整的训练数据集
#         train_dataset = rgbt_data(
#             data_dir=self.opt.rgbt_path,
#             split='train',
#             img_size=640,
#             use_scheme='A',
#             augment=True
#         )
#         import os
#         from torch.utils.data import Subset
#         import torch
#
#         # 1. 先初始化完整的 Train 数据集
#         train_dataset = rgbt_data(
#             data_dir=self.opt.rgbt_path,
#             split='train',
#             augment=True,
#             ir_gaussian_blur=True,
#             ir_normalize_method='minmax',
#             cache=True
#         )
#
#         # 2. 物理检查 val 文件夹是否存在 (根据你数据集的实际结构修改 'val' 路径)
#         # 假设你的路径结构是 self.opt.rgbt_path/images/val 或者类似结构
#         val_images_dir = os.path.join(self.opt.rgbt_path, 'val')  # 请根据实际路径修改，如 'images/val'
#
#         if os.path.exists(val_images_dir):
#             # 存在则正常加载
#             val_dataset = rgbt_data(
#                 data_dir=self.opt.rgbt_path,
#                 split='val',
#                 augment=False,
#                 ir_gaussian_blur=True,
#                 ir_normalize_method='minmax',
#                 cache=True
#             )
#         else:
#             # 3. 不存在时，通过深度拷贝或 Subset 保留原属性划分
#             self.logger.info("Val directory not found, splitting train dataset 80/20")
#
#             total_len = len(train_dataset)
#             train_len = int(0.8 * total_len)
#
#             # 生成随机索引
#             generator = torch.Generator().manual_seed(42)
#             indices = torch.randperm(total_len, generator=generator).tolist()
#
#             train_indices = indices[:train_len]
#             val_indices = indices[train_len:]
#
#             # 关键：我们需要一份不带数据增强的 dataset 作为 val 的基底
#             import copy
#             val_base_dataset = copy.copy(train_dataset)
#             val_base_dataset.augment = False  # 验证集关闭数据增强！
#
#             # 使用 Subset 包装，但在外部如果需要访问 dataset 的属性，可以通过 .dataset 访问
#             train_dataset = Subset(train_dataset, train_indices)
#             val_dataset = Subset(val_base_dataset, val_indices)
#
#             # 动态为 Subset 绑定 collate_fn (目标检测必备)
#             if hasattr(train_dataset.dataset, 'collate_fn'):
#                 train_dataset.collate_fn = train_dataset.dataset.collate_fn
#                 val_dataset.collate_fn = val_base_dataset.collate_fn
#
#         test_dataset = rgbt_data(
#             data_dir=self.opt.rgbt_path,
#             split='test',
#             augment=False,
#             ir_gaussian_blur=True,
#             ir_normalize_method='minmax',
#             cache=True
#         )
#
#         proxy_dataset_ratio = getattr(args, 'proxy_dataset_ratio', None)  # 从命令行参数获取
#         print(f"Proxy dataset ratio: {proxy_dataset_ratio}")
#
#         # 【修复】只有当 proxy_dataset_ratio 有效时才进行采样
#         if proxy_dataset_ratio is not None and proxy_dataset_ratio > 0:
#             for key in ['train', 'dev']:
#                 # 确定当前要处理的数据集
#                 current_dataset = train_dataset if key == 'train' else val_dataset
#                 total_size = len(current_dataset)
#                 proxy_dataset_size = int(total_size * proxy_dataset_ratio)
#
#                 # 【修复】在循环内生成随机索引
#                 indices = torch.randperm(total_size, generator=torch.Generator().manual_seed(42)).tolist()
#
#                 if key == 'train':
#                     train_dataset = Subset(train_dataset, indices[:proxy_dataset_size])
#                     self.logger.info(f"Using proxy dataset (train): {proxy_dataset_size} samples (from {total_size})")
#                 else:
#                     val_dataset = Subset(val_dataset, indices[:proxy_dataset_size])
#                     self.logger.info(f"Using proxy dataset (dev): {proxy_dataset_size} samples (from {total_size})")
#
#
#         # 判断是否在 DDP 环境下运行
#         is_ddp = self.args.parallel
#         train_sampler = DistributedSampler(train_dataset) if is_ddp else None
#         val_sampler = DistributedSampler(val_dataset, shuffle=False) if is_ddp else None
#         test_sampler = DistributedSampler(test_dataset, shuffle=False) if is_ddp else None
#
#         # 创建 DataLoaders
#         # self.dataloaders = {
#         #     'train': DataLoader(
#         #         train_dataset,
#         #         batch_size=args.batchsize,
#         #         shuffle=True,
#         #         num_workers=args.num_workers,
#         #         drop_last=True,
#         #         collate_fn=rgbt_collate_fn
#         #     ),
#         #     'dev': DataLoader(
#         #         val_dataset,
#         #         batch_size=args.batchsize,
#         #         shuffle=False,
#         #         num_workers=args.num_workers,
#         #         drop_last=False,
#         #         collate_fn=rgbt_collate_fn
#         #     ),
#         #     'test': DataLoader(
#         #         test_dataset,
#         #         batch_size=args.batchsize,
#         #         shuffle=False,
#         #         num_workers=args.num_workers,
#         #         drop_last=False,
#         #         collate_fn=rgbt_collate_fn
#         #     )
#         # }
#         self.dataloaders = {
#             'train': DataLoader(
#                 train_dataset,
#                 batch_size=args.batchsize,
#                 shuffle=(train_sampler is None), # 使用 Sampler 时 shuffle 必须为 False
#                 sampler=train_sampler,           # 【关键】传入 Sampler
#                 num_workers=args.num_workers,
#                 drop_last=True,
#                 collate_fn=rgbt_collate_fn
#             ),
#             'dev': DataLoader(
#                 val_dataset,
#                 batch_size=args.batchsize,
#                 shuffle=False,
#                 sampler=val_sampler,             # 【关键】传入 Sampler
#                 num_workers=args.num_workers,
#                 drop_last=False,
#                 collate_fn=rgbt_collate_fn
#             ),
#             'test': DataLoader(
#                 test_dataset,
#                 batch_size=args.batchsize,
#                 shuffle=False,
#                 sampler=test_sampler,
#                 num_workers=args.num_workers,
#                 drop_last=False,
#                 collate_fn=rgbt_collate_fn
#             )
#         }
#         # self.logger.info(f"Dataset split - Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
#
#     def search(self):
#         best_genotype = rgbt.train_darts_model(self.dataloaders,
#                                                     self.args,
#                                                     self.opt,
#                                                     self.device,
#                                                     self.logger)
#         return best_genotype
class RGBT_Searcher():
    def __init__(self, args, device, logger):
        self.args = args
        self.device = device
        self.logger = logger

        self.opt = parse_opts(self.args)

        # 🔑 第二步：加载数据集配置
        yaml_path = self.args.yaml_path  # 根据你的数据集 YAML 路径修改
        data_info = check_det_dataset(yaml_path)

        train_path = data_info['train']
        val_path = data_info.get('val', None)
        test_path = data_info.get('test', None)
        self.args.num_classes = data_info['nc']
        self.args.class_names = data_info['names']
        # 🔑 第三步：配置 YOLO 参数
        cfg = get_cfg(cfg=DEFAULT_CFG)
        cfg.channels = 6  # 6 通道双模态
        cfg.imgsz = 640

        # 设置 channels 信息
        data_info['channels'] = 6

        stride = 32

        # 🔑 第四步：创建数据集
        train_dataset = build_yolo_dataset(
            cfg, train_path, args.batchsize, data_info,
            mode='train', rect=False, stride=stride
        )

        if val_path:
            val_dataset = build_yolo_dataset(
                cfg, val_path, args.batchsize, data_info,
                mode='val', rect=False, stride=stride
            )
        else:
            # 如果没有 val，从 train 中划分
            from torch.utils.data import random_split
            total_len = len(train_dataset)
            train_len = int(0.8 * total_len)
            val_len = total_len - train_len

            train_dataset, val_dataset = random_split(
                train_dataset, [train_len, val_len],
                generator=torch.Generator().manual_seed(42)
            )

        if test_path:
            test_dataset = build_yolo_dataset(
                cfg, test_path, args.batchsize, data_info,
                mode='test', rect=False, stride=stride
            )
        else:
            test_dataset = val_dataset  # 复用 val 作为 test

        # 🔑 第五步：Proxy Dataset 采样
        proxy_dataset_ratio = getattr(args, 'proxy_dataset_ratio', None)
        if proxy_dataset_ratio is not None and proxy_dataset_ratio != 1.0:
            for key in ['train', 'dev']:
                current_dataset = train_dataset if key == 'train' else val_dataset
                total_size = len(current_dataset)
                proxy_size = int(total_size * proxy_dataset_ratio)

                indices = torch.randperm(total_size, generator=torch.Generator().manual_seed(42)).tolist()

                if key == 'train':
                    train_dataset = Subset(train_dataset, indices[:proxy_size])
                    self.logger.info(f"Using proxy dataset (train): {proxy_size} samples (from {total_size})")
                else:
                    val_dataset = Subset(val_dataset, indices[:proxy_size])
                    self.logger.info(f"Using proxy dataset (dev): {proxy_size} samples (from {total_size})")

        # 🔑 第六步：DDP Sampler
        is_ddp = self.args.parallel
        if is_ddp:
            rank = int(os.getenv("RANK", -1))
            print(f"Rank: {rank}")
        else:
            rank = -1
        self.dataloaders = {'train':build_dataloader(train_dataset, args.batchsize, workers=4, shuffle=True, rank=rank),
                            'dev': build_dataloader(val_dataset, args.batchsize, workers=4, shuffle=False, rank=rank),
                            'test': build_dataloader(test_dataset, args.batchsize, workers=4, shuffle=False, rank=rank),
                            }
        self.logger.info(
            f"Dataset split - Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
        self.logger.info(f"Channels: {train_dataset.channels if hasattr(train_dataset, 'channels') else 6}")

    def search(self):
        best_genotype = rgbt.train_darts_model(self.dataloaders,
                                               self.args,
                                               self.opt,
                                               self.device,
                                               self.logger)
        return best_genotype