# import argparse
# import time
# import glob
# import logging
# import sys
# import os
# import numpy as np
# import pickle
# import torch
# import torch.backends.cudnn as cudnn
# import torch.optim as op
# import torch.distributed as dist
# import torch.multiprocessing as mp
# from torch.nn.parallel import DistributedDataParallel as DDP
# from torch.utils.data import DataLoader, DistributedSampler
#
# # 导入项目核心模块
# from models.search.rgbt_darts_searchable import Found_RGB_IR_Net
# from datasets.rgbt_det import RGBTDataset, collate_fn
# from models.search.train_searchable.rgbt import train_yolo_nas, test_yolo_nas
# from models.search.plot_genotype import Plotter
# from models.utils import parse_opts  # 假设你有一个辅助函数，如果没有可以注释掉相关行
#
#
# def parse_args():
#     parser = argparse.ArgumentParser(description='Train/Eval Found RGB-T Architecture')
#
#     # --- 实验目录管理 (参照 ego.py) ---
#     parser.add_argument('--seed', type=int, default=2, help='random seed')
#     parser.add_argument('--search_exp_dir', type=str, help='Path to the search experiment directory', default="final_exp/ego/search-EXP-20260422-162640")
#     parser.add_argument('--eval_exp_dir', type=str, help='Path to a specific evaluation sub-directory', default=None)
#     parser.add_argument('--save', type=str, default='EXP', help='where to save the experiment')
#
#     # --- 数据集与硬件 ---
#     parser.add_argument('--datadir', type=str, default='D:/EXPR/data/LLVIP', help='data directory')
#     parser.add_argument('--parallel', help='Use several GPUs (DDP)', action='store_true', default=False)
#     parser.add_argument('--j', dest='num_workers', type=int, help='Dataloader CPUs', default=8)
#
#     # --- 学习设置 ---
#     parser.add_argument('--batchsize', type=int, default=16, help='batch size per GPU')
#     parser.add_argument('--epochs', type=int, default=50, help='training epochs')
#     parser.add_argument('--drpt', type=float, default=0.2, help='dropout')
#
#     # --- NAS 架构参数 (必须与搜索时一致) ---
#     parser.add_argument('--num_input_nodes', type=int, default=6)
#     parser.add_argument('--num_keep_edges', type=int, default=2)
#     parser.add_argument('--C', type=int, default=128)
#     parser.add_argument('--L', type=int, default=8)
#     parser.add_argument('--multiplier', type=int, default=2)
#     parser.add_argument('--steps', type=int, default=2)
#     parser.add_argument('--node_multiplier', type=int, help='node output concat', default=2)
#     parser.add_argument('--node_steps', type=int, help='inner node steps', default=2)
#     # --- YOLO 与优化器 ---
#     parser.add_argument('--yolo_yaml', type=str, default='yolo11n.yaml')
#     parser.add_argument('--num_classes', type=int, default=1)
#     parser.add_argument('--rgb_cp', type=str, default='yolo11n.pt', help='Pretrained RGB backbone')
#     parser.add_argument('--ir_cp', type=str, default='yolo11n.pt', help='Pretrained IR backbone')
#
#     parser.add_argument('--weight_decay', type=float, default=3e-4)
#     parser.add_argument('--eta_max', type=float, default=0.003, help='Max learning rate')
#     parser.add_argument('--eta_min', type=float, default=0.000001, help='Min learning rate')
#     parser.add_argument('--Ti', type=int, default=5, help='Cosine scheduler Ti')
#     parser.add_argument('--Tm', type=int, default=2, help='Cosine scheduler Tm')
#
#     return parser.parse_args()
#
#
# def setup_ddp(rank, world_size):
#     os.environ['MASTER_ADDR'] = 'localhost'
#     os.environ['MASTER_PORT'] = '12355'
#     # Windows 下使用 gloo，Linux 下使用 nccl
#     backend = "gloo" if os.name == 'nt' else "nccl"
#     dist.init_process_group(backend, rank=rank, world_size=world_size)
#     torch.cuda.set_device(rank)
#
#
# def cleanup_ddp():
#     dist.destroy_process_group()
#
#
# class OptWrapper:
#     """用于传递参数给 Found_RGB_IR_Net 的简单包装类"""
#
#     def __init__(self, args, rank):
#         self.device = f'cuda:{rank}'
#         self.rgb_cp = args.rgb_cp
#         self.ir_cp = args.ir_cp
#         self.num_classes = args.num_classes
#         self.multiplier = args.multiplier
#         self.steps = args.steps
#         self.num_keep_edges = args.num_keep_edges
#
#
# def main_worker(rank, world_size, args, genotype, logger, plotter):
#     """DDP 工作进程主函数"""
#     if world_size > 1:
#         setup_ddp(rank, world_size)
#     device = torch.device(f"cuda:{rank}")
#
#     # 1. 准备数据
#     train_dataset = RGBTDataset(data_dir=args.datadir, split='train', img_size=640, augment=True)
#     val_dataset = RGBTDataset(data_dir=args.datadir, split='test', img_size=640, augment=False)
#
#     if world_size > 1:
#         train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
#         val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)
#     else:
#         train_sampler, val_sampler = None, None
#
#     dataloaders = {
#         'train': DataLoader(train_dataset, batch_size=args.batchsize, sampler=train_sampler,
#                             collate_fn=collate_fn, num_workers=args.num_workers, pin_memory=True,
#                             shuffle=(train_sampler is None)),
#         'dev': DataLoader(val_dataset, batch_size=args.batchsize, sampler=val_sampler,
#                           collate_fn=collate_fn, num_workers=args.num_workers, pin_memory=True),
#         'test': DataLoader(val_dataset, batch_size=args.batchsize, sampler=val_sampler,
#                            collate_fn=collate_fn, num_workers=args.num_workers, pin_memory=True)
#     }
#     dataset_sizes = {x: len(dataloaders[x]) for x in ['train', 'dev', 'test']}
#
#     # 2. 初始化模型
#     opt_wrapper = OptWrapper(args, rank)
#     model = Found_RGB_IR_Net(args, opt_wrapper, genotype)
#
#     # 确保模型在正确的设备上（在DDP包装之前）
#     model.to(device)
#
#     if world_size > 1 and args.parallel:
#         model = DDP(model, device_ids=[rank], output_device=rank, find_unused_parameters=True)
#
#     # 3. 优化器与调度器
#     params = model.module.parameters() if (world_size > 1 and args.parallel) else model.parameters()
#     optimizer = op.Adam(params, lr=args.eta_max, weight_decay=1e-4)
#     scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
#
#     # 4. 执行训练或评估
#     status = 'eval'
#     if rank == 0:
#         logger.info("Starting Training/Evaluation...")
#
#     # 调用我们在 rgbt.py 中写好的训练函数
#     best_map, best_genotype = train_yolo_nas(
#         model, None, optimizer, scheduler, dataloaders, dataset_sizes,
#         device, args.epochs, (world_size > 1 and args.parallel), logger, plotter, args, status
#     )
#
#     if rank == 0:
#         logger.info(f"Final Best mAP@50: {best_map:.4f}")
#
#     if world_size > 1:
#         cleanup_ddp()
#
#
# if __name__ == "__main__":
#     args = parse_args()
#
#     # --- 目录与日志配置 (严格参照 ego.py) ---
#     test_only = False
#     if args.eval_exp_dir:
#         test_only = True
#         args.save = os.path.join(args.eval_exp_dir, f"test-{time.strftime('%Y%m%d-%H%M%S')}")
#         best_genotype_path = os.path.join(args.eval_exp_dir, 'best', 'best_test_genotype.pkl')
#     else:
#         args.save = os.path.join(args.search_exp_dir, f"eval-{time.strftime('%Y%m%d-%H%M%S')}")
#         best_genotype_path = os.path.join(args.search_exp_dir, 'best', 'best_genotype.pkl')
#
#     os.makedirs(args.save, exist_ok=True)
#
#     log_format = '%(asctime)s %(message)s'
#     logging.basicConfig(stream=sys.stdout, level=logging.INFO, format=log_format, datefmt='%m/%d %I:%M:%S %p')
#     fh = logging.FileHandler(os.path.join(args.save, 'log.txt'))
#     fh.setFormatter(logging.Formatter(log_format))
#     logger = logging.getLogger()
#     logger.addHandler(fh)
#     logger.info("args = %s", args)
#
#     # --- 随机种子 ---
#     np.random.seed(args.seed)
#     torch.manual_seed(args.seed)
#     cudnn.benchmark = True
#     torch.cuda.manual_seed_all(args.seed)
#
#     # --- 加载 Genotype ---
#     logger.info(f"Loading genotype from: {best_genotype_path}")
#     with open(best_genotype_path, 'rb') as f:
#         genotype = pickle.load(f)
#     logger.info(f"Genotype: {genotype}")
#
#     # --- 绘图工具 ---
#     plotter = Plotter(args)
#
#     # --- 启动 DDP ---
#     world_size = torch.cuda.device_count()
#     if world_size > 1 and args.parallel:
#         logger.info(f"Using DDP with {world_size} GPUs")
#         mp.spawn(main_worker, args=(world_size, args, genotype, logger, plotter), nprocs=world_size, join=True)
#     else:
#         logger.info("Using Single GPU")
#         main_worker(0, 1, args, genotype, logger, plotter)
import numpy as np
import torch
import argparse
import time
import glob
import logging
import sys
import os
import pickle

import torch.backends.cudnn as cudnn
import torch.optim as op
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset

import models.search.darts.utils as utils
import models.auxiliary.scheduler as sc
import torchvision.transforms as transforms

# RGBT 专用模块导入
from datasets.rgbt_det import RGBTDataset, collate_fn
from models.search.rgbt_darts_searchable import Found_RGB_IR_Net
from models.search.train_searchable.rgbt import train_yolo_nas, test_yolo_nas
from models.search.plot_genotype import Plotter
import torch.nn.functional as F

from ultralytics.cfg import get_cfg
from ultralytics.data import build_yolo_dataset, build_dataloader
from ultralytics.data.utils import check_det_dataset
from ultralytics.nn import load_checkpoint
from ultralytics.utils import DEFAULT_CFG


class OptWrapper:
    """用于传递参数给 Found_RGB_IR_Net 的辅助包装类"""

    def __init__(self, device):
        self.device = device


def parse_args():
    parser = argparse.ArgumentParser(description='Found RGB-T Architecture Training & Evaluation')

    # --- DDP 专用 ---
    parser.add_argument('--local_rank', type=int, default=0, help='Local rank for distributed training')

    parser.add_argument('--seed', type=int, default=2, help='random seed')
    parser.add_argument('--save', type=str, default='EXP', help='where to save the experiment')

    # loading searching experiment, if not None, perform evaluation
    parser.add_argument('--search_exp_dir', type=str, help='evaluate which search exp', default="final_exp/llvip/search-EXP-20260715-101126")
    # loading evaluation experiment, if not None, perform test
    parser.add_argument('--eval_exp_dir', type=str, help='test which eval exp', default=None)
    parser.add_argument('--yaml_path', type=str, help='yaml path', default='LLVIP-traintest.yaml')
    # dataset and data paralleld
    parser.add_argument('--datadir', type=str, help='data directory', default='D:/EXPR/data/LLVIP')
    parser.add_argument('--small_dataset', action='store_true', default=False, help='use mini dataset for debugging')
    parser.add_argument('--num_workers', type=int, help='Dataloader CPUS', default=4)
    parser.add_argument('--parallel', help='Use several GPUs (DDP)', action='store_true', default=False)

    # basic learning settings
    parser.add_argument('--batchsize', type=int, help='batch size per GPU', default=32)
    parser.add_argument('--epochs', type=int, help='training epochs', default=100)
    parser.add_argument("--drpt", action="store", default=0.1, dest="drpt", type=float, help="dropout")

    # NAS Architecture params
    parser.add_argument('--num_input_nodes', type=int, help='cell input', default=2)
    parser.add_argument('--num_keep_edges', type=int, help='cell step connect', default=2)
    parser.add_argument('--C', type=int, help='channels for conv layer', default=128)
    parser.add_argument('--L', type=int, help='length after conv and pool', default=8)
    parser.add_argument('--multiplier', type=int, help='cell output concat', default=1)
    parser.add_argument('--steps', type=int, help='cell steps', default=1)
    parser.add_argument('--node_steps', type=int, help='inner node steps', default=2)
    parser.add_argument('--node_multiplier', type=int, help='inner node output concat', default=2)

    # YOLO & Optimizer Settings
    parser.add_argument('--num_classes', type=int, help='output dimension', default=1)
    parser.add_argument('--rgb_cp', type=str, default='rgb.pt', help='Pretrained RGB backbone')
    parser.add_argument('--ir_cp', type=str, default='ir.pt', help='Pretrained IR backbone')
    parser.add_argument('--yolo_yaml', type=str, default='yolo11n.yaml')

    parser.add_argument('--eta_max', type=float, help='max learning rate', default=0.003)
    parser.add_argument('--eta_min', type=float, help='min laerning rate', default=0.000001)
    parser.add_argument('--Ti', type=int, help='for cosine annealing scheduler, epochs Ti', default=5)
    parser.add_argument('--Tm', type=int, help='for cosine annealing scheduler, epochs multiplier Tm', default=2)
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='weight decay')

    return parser.parse_args()


def get_dataloaders(args, is_ddp):
    yaml_path = args.yaml_path  # 根据你的数据集 YAML 路径修改
    data_info = check_det_dataset(yaml_path)

    train_path = data_info['train']
    val_path = data_info.get('val', None)
    test_path = data_info.get('test', None)

    # 🔑 第三步：配置 YOLO 参数
    cfg = get_cfg(cfg=DEFAULT_CFG)
    cfg.channels = 6  # 6 通道双模态
    cfg.imgsz = 640
    args.class_names = data_info['names']
    args.num_classes = data_info['nc']
    # 设置 channels 信息
    data_info['channels'] = 6

    stride = 32

    # 🔑 第四步：创建数据集
    train_dataset = build_yolo_dataset(
        cfg, train_path, args.batchsize, data_info,
        mode='train', rect=False, stride=stride
    )

    # if val_path:
    #     val_dataset = build_yolo_dataset(
    #         cfg, val_path, args.batchsize, data_info,
    #         mode='val', rect=False, stride=stride
    #     )
    # else:
    #     # 如果没有 val，从 train 中划分
    #     from torch.utils.data import random_split
    #     total_len = len(train_dataset)
    #     train_len = int(0.8 * total_len)
    #     val_len = total_len - train_len
    #
    #     train_dataset, val_dataset = random_split(
    #         train_dataset, [train_len, val_len],
    #         generator=torch.Generator().manual_seed(42)
    #     )

    if test_path:
        test_dataset = build_yolo_dataset(
            cfg, test_path, args.batchsize, data_info,
            mode='test', rect=False, stride=stride
        )


    # 🔑 第六步：DDP Sampler
    is_ddp = args.parallel
    if is_ddp:
        rank = int(os.getenv("RANK", -1))
        print(f"Rank: {rank}")
    else:
        rank = -1
    dataloaders = {'train':build_dataloader(train_dataset, 32, workers=4, shuffle=True, rank=rank),
                        # 'dev': build_dataloader(val_dataset, 32, workers=4, shuffle=False, rank=rank),
                        'test': build_dataloader(test_dataset, 32, workers=4, shuffle=False, rank=rank),
                        }
    return dataloaders


def train_model(model, dataloaders, args, device, logger, is_ddp):
    """训练循环准备 (完全对齐 mmimdb 的形式)"""
    dataset_sizes = {x: len(dataloaders[x].dataset) for x in ['train', 'test']}
    local_rank = 0

    # optimizer and scheduler
    params = model.central_params()
    optimizer = op.Adam(params, lr=args.eta_max, weight_decay=args.weight_decay)

    num_batches_per_epoch = len(dataloaders['train'])
    scheduler = sc.LRCosineAnnealingScheduler(args.eta_max, args.eta_min, args.Ti, args.Tm, num_batches_per_epoch)
    if torch.cuda.device_count() > 1 and args.parallel:
        # 初始化DDP环境
        import torch.distributed as dist
        from torch.nn.parallel import DistributedDataParallel as DDP

        if not dist.is_initialized():
            dist.init_process_group(backend='nccl')

        local_rank = dist.get_rank()
        world_size = dist.get_world_size()

        # 设置当前设备
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")

        print(f"使用DDP训练，本地rank: {local_rank}, 总进程数: {world_size}")
    # 转换为 DDP 模型
    model.to(device)
    if is_ddp:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
        # actual_model = model.module
    else:
        if torch.cuda.device_count() > 1 and args.parallel:
            model = torch.nn.DataParallel(model)
    plotter = Plotter(args)
    status = 'eval'  # Found阶段为eval状态，搜索阶段为search

    # 调用修改后的 rgbt.py 内部训练逻辑
    results = train_yolo_nas(
        model, None, optimizer, scheduler, dataloaders, dataset_sizes,
        device, args.epochs, is_ddp, logger, plotter, args, status
    )

    return results


def test_model(model, dataloaders, args, device, logger, test_model_path, is_ddp):
    """测试阶段准备"""
    # 兼容 DDP 保存和普通保存的权重加载
    # state_dict = torch.load(test_model_path, map_location=device)
    # if hasattr(state_dict, 'state_dict'):
    #     model.load_state_dict(state_dict.state_dict())
    # else:
    #     model.load_state_dict(state_dict)

    model.to(device)
    model.eval()

    if is_ddp:
        model = DDP(model, device_ids=[args.local_rank], output_device=args.local_rank, find_unused_parameters=False)
    else:
        actual_model = model

    dataset_sizes = {x: len(dataloaders[x].dataset) for x in ['test']}
    genotype = actual_model.genotype()

    # 调用修改后的 rgbt.py 内部测试逻辑
    test_map50 = test_yolo_nas(model, dataloaders, dataset_sizes, genotype, device, logger, args)

    return test_map50


if __name__ == "__main__":
    # ===================== 初始化 TensorBoard =====================
    # 自动生成日志文件夹，按时间区分    # writer = SummaryWriter(log_dir="./runs/RGBT_DARTS_VIS")
    #     # print("✅ TensorBoard 已启动，日志保存到: ./runs/RGBT_DARTS_VIS")

    # ==============================================================
    args = parse_args()
    test_only = False
    test_model_path = None

    # ================= DDP 环境与主进程绝对判定 =================
    # 获取最真实的物理进程 Rank。如果是单卡运行，默认也是 0。
    actual_local_rank = int(os.environ.get("LOCAL_RANK", 0))
    args.local_rank = actual_local_rank

    # 【最核心的修改】：只有 actual_local_rank 是 0 的进程，才有资格写文件！
    is_main_process = (actual_local_rank == 0)

    is_ddp = False
    if torch.cuda.device_count() > 1 and args.parallel:
        dist.init_process_group(backend='nccl')
        is_ddp = True
        torch.cuda.set_device(args.local_rank)
        device = torch.device(f"cuda:{args.local_rank}")
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # ================= 路径配置与目录创建 =================
    if args.eval_exp_dir != None:
        test_only = True
        args.save = 'test-{}-{}'.format(args.save, time.strftime("%Y%m%d-%H%M%S"))
        args.save = os.path.join(args.eval_exp_dir, args.save)

        best_test_model_path = os.path.join(args.eval_exp_dir, 'best', 'best_test_model.pt')
        best_genotype_path = os.path.join(args.eval_exp_dir, 'best', 'best_test_genotype.pkl')

    elif args.search_exp_dir != None:
        best_genotype_path = os.path.join(args.search_exp_dir, 'best', 'best_genotype.pkl')
        args.save = 'eval-{}-{}'.format(args.save, time.strftime("%Y%m%d-%H%M%S"))
        args.save = os.path.join(args.search_exp_dir, args.save)

    # 随机种子设置
    np.random.seed(args.seed)
    cudnn.benchmark = False
    torch.manual_seed(args.seed)
    cudnn.enabled = True
    torch.cuda.manual_seed(args.seed)

    # ================= 【严格隔离】仅主进程可以执行的 I/O 操作 =================
    if is_main_process:
        print(f"DEBUG: I am the ONLY Main Process (Rank {actual_local_rank}). Creating directories...")
        utils.create_exp_dir(args.save, scripts_to_save=None)

        log_format = '%(asctime)s %(message)s'
        logging.basicConfig(stream=sys.stdout, level=logging.INFO,
                            format=log_format, datefmt='%m/%d %I:%M:%S %p')
        fh = logging.FileHandler(os.path.join(args.save, 'log.txt'))
        fh.setFormatter(logging.Formatter(log_format))
        logger = logging.getLogger()
        logger.addHandler(fh)

        logging.info("args = %s", args)
    else:
        # 非主进程必须等待主进程把文件夹建好！
        if is_ddp:
            dist.barrier()  # 阻塞其他进程，直到主进程完成 I/O

        logger = logging.getLogger()
        logger.setLevel(logging.WARNING)

    if is_ddp and is_main_process:
        dist.barrier()  # 主进程释放阻塞信号

    # ================= 模型构建与训练评估 =================
    opt = OptWrapper(device)

    if is_main_process:
        logger.info(f"Loading genotype from: {best_genotype_path}")

    with open(best_genotype_path, 'rb') as f:
        genotype = pickle.load(f)

    # 初始化固定架构的模型
    model = Found_RGB_IR_Net(args, opt, genotype)
    # model, _ = load_checkpoint("D:/Experiments/RGBT(Single)/rgb.pt", device=device)

    # 获取数据
    dataloaders = get_dataloaders(args, is_ddp)

    start_time = time.time()
    model_map = None

    if test_only:
        model_map = test_model(model, dataloaders, args, device, logger, best_test_model_path, is_ddp)
    else:
        model_map = train_model(model, dataloaders, args, device, logger, is_ddp)

    time_elapsed = time.time() - start_time

    # ================= 结束清理 =================
    if isinstance(model_map, dict):
        logger.info('Final model mAP@50: {:.4f}, mAP@50-95: {:.4f}'.format(
            model_map.get('map50', 0), model_map.get('map', 0)))
    else:
        logger.info('Final model mAP@50: {}'.format(model_map))
