import torch
import torch.optim as op
import numpy as np
from numpy import indices
from torch.utils.data import DataLoader, random_split, Subset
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

class RGBT_Searcher():
    def __init__(self, args, device, logger):
        self.args = args
        self.device = device
        self.logger = logger

        self.opt = parse_opts(self.args)
        
        # 加载完整的训练数据集
        train_dataset = rgbt_data(
            data_dir=self.opt.rgbt_path, 
            split='train',
            img_size=640,
            use_scheme='A',
            augment=True
        )
        
        # # ===== 代理数据集采样 =====

        #
        #     # 生成随机索引
        #     indices = torch.randperm(total_size, generator=torch.Generator().manual_seed(42)).tolist()
        #     selected_indices = indices[:proxy_dataset_size]
        #
        #     # 创建子集
        #     full_dataset = Subset(full_dataset, selected_indices)
        #     self.logger.info(f"Using proxy dataset: {proxy_dataset_size} samples (from {total_size})")
        #
        # # 计算训练集和验证集的划分比例
        # val_ratio = getattr(args, 'val_ratio', 0.2)  # 默认 20% 作为验证集
        # train_size = int((1 - val_ratio) * len(full_dataset))
        # val_size = len(full_dataset) - train_size
        #
        # # 随机划分训练集和验证集
        # train_dataset, val_dataset = random_split(
        #     full_dataset,
        #     [train_size, val_size],
        #     generator=torch.Generator().manual_seed(42)  # 固定随机种子保证可复现
        # )
        
        # 创建测试集（如果存在独立的测试目录）
        # try:
        #     test_dataset = rgbt_data(
        #         data_dir=self.opt.rgbt_path,
        #         split='val',  # 假设 val 目录作为测试集
        #         img_size=640,
        #         use_scheme='A',
        #         augment=False
        #     )
        # except FileNotFoundError:
        #     # 如果没有独立的测试集，使用验证集代替
        #     self.logger.warning("Test dataset not found, using validation set for testing")
        #     test_dataset = val_dataset
        val_dataset = rgbt_data(
            data_dir=self.opt.rgbt_path,
            split='test',  # 假设 val 目录作为测试集
            img_size=640,
            use_scheme='A',
            augment=False
        )
        proxy_dataset_ratio = getattr(args, 'proxy_dataset_ratio', None)  # 从命令行参数获取
        print(f"Proxy dataset ratio: {proxy_dataset_ratio}")
        
        # 【修复】只有当 proxy_dataset_ratio 有效时才进行采样
        if proxy_dataset_ratio is not None and proxy_dataset_ratio > 0:
            for key in ['train', 'dev']:
                # 确定当前要处理的数据集
                current_dataset = train_dataset if key == 'train' else val_dataset
                total_size = len(current_dataset)
                proxy_dataset_size = int(total_size * proxy_dataset_ratio)
                
                # 【修复】在循环内生成随机索引
                indices = torch.randperm(total_size, generator=torch.Generator().manual_seed(42)).tolist()
                
                if key == 'train':
                    train_dataset = Subset(train_dataset, indices[:proxy_dataset_size])
                    self.logger.info(f"Using proxy dataset (train): {proxy_dataset_size} samples (from {total_size})")
                else:
                    val_dataset = Subset(val_dataset, indices[:proxy_dataset_size])
                    self.logger.info(f"Using proxy dataset (dev): {proxy_dataset_size} samples (from {total_size})")
        
        test_dataset = val_dataset
        # 创建 DataLoaders
        self.dataloaders = {
            'train': DataLoader(
                train_dataset, 
                batch_size=args.batchsize, 
                shuffle=True, 
                num_workers=args.num_workers,
                drop_last=True,
                collate_fn=rgbt_collate_fn
            ),
            'dev': DataLoader(
                val_dataset, 
                batch_size=args.batchsize, 
                shuffle=False, 
                num_workers=args.num_workers,
                drop_last=False,
                collate_fn=rgbt_collate_fn
            ),
            'test': DataLoader(
                test_dataset, 
                batch_size=args.batchsize, 
                shuffle=False, 
                num_workers=args.num_workers,
                drop_last=False,
                collate_fn=rgbt_collate_fn
            )
        }
        
        # self.logger.info(f"Dataset split - Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

    def search(self):
        best_genotype = rgbt.train_darts_model(self.dataloaders,
                                                    self.args,
                                                    self.opt,
                                                    self.device,
                                                    self.logger)
        return best_genotype