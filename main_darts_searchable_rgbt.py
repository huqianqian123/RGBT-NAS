import argparse
import time
import glob
import logging
import sys
import os
import numpy as np

import torch
import torch.backends.cudnn as cudnn

import models.darts_searchable as S
import models.search.darts.utils as utils


def parse_args():
    parser = argparse.ArgumentParser(description='Modality optimization.')
    
    # 添加DDP相关的参数（这些参数由torchrun自动传递）
    parser.add_argument('--local_rank', type=int, default=0, help='Local rank for distributed training')
    
    parser.add_argument('--seed', type=int, default=2, help='random seed')
    # experiment directory
    parser.add_argument('--save', type=str, default='EXP', help='where to save the experiment')
    parser.add_argument('--yaml_path', type=str, help='yaml path',default='LLVIP.yaml')
    # pretrained backbone checkpoints and annotations
    parser.add_argument('--checkpointdir', type=str, help='pretrained checkpoints and annotations dir',
                        default='checkpoints/rgbt/llvip')
    parser.add_argument('--annotation', default='egogestureall_but_None.json', type=str, help='Annotation file path')
    parser.add_argument('--rgb_cp', type=str, help='rgb video model pth path',
                        default='rgb.pt')
    parser.add_argument('--ir_cp', type=str, help='ir video model pth path',
                        default='ir.pt')
    parser.add_argument('--num_classes',type=int, help='number of classes', default=1)
    # dataset and data parallel
    parser.add_argument('--datadir', type=str, help='data directory',
                        default='/home/hqq/data/llvip')
    parser.add_argument('--small_dataset', action='store_true', default=False, help='use mini dataset for debugging')
    parser.add_argument('--parallel', help='Use several GPUs', action='store_true', dest='parallel',
                        default=False)
    parser.add_argument('--num_workers', dest='num_workers', type=int, help='Dataloader CPUS', default=4)
    parser.add_argument('--proxy_dataset_ratio',type=float, help='proxy dataset ratio', default=1.0)
    # basic learning settings
    parser.add_argument('--batchsize', type=int, help='batch size', default=32)
    parser.add_argument('--epochs', type=int, help='training epochs', default=50)
    parser.add_argument("--drpt", action="store", default=0, dest="drpt", type=float, help="dropout")
    parser.add_argument('--begin_search_epoch', type=int, help='begin search epoch number', default=0)
    # number of input features

    parser.add_argument('--num_input_nodes', type=int, help='total number of modality features', default=2)
    parser.add_argument('--num_keep_edges', type=int, help='cells and steps will have 2 input edges', default=2)

    # for cells and steps and inner representation size
    parser.add_argument('--C', type=int, help='channels', default=128)
    parser.add_argument('--L', type=int, help='length after pool', default=8)
    parser.add_argument('--multiplier', type=int, help='cell output concat', default=1)
    parser.add_argument('--steps', type=int, help='cell steps', default=1)
    parser.add_argument('--node_multiplier', type=int, help='inner node output concat', default=2)
    parser.add_argument('--node_steps', type=int, help='inner node steps', default=2)

    # number of classes
    parser.add_argument('--num_outputs', type=int, help='output dimension', default=1)

    # archtecture optimizer
    parser.add_argument('--arch_learning_rate', type=float, default=0.003, help='learning rate for arch encoding')
    parser.add_argument('--arch_weight_decay', type=float, default=1e-3, help='weight decay for arch encoding')

    # network optimizer and scheduler
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='weight decay')
    parser.add_argument('--eta_max', type=float, help='for cosine annealing scheduler, max learning rate',
                        default=0.003)
    parser.add_argument('--eta_min', type=float, help='for cosine annealing scheduler, max learning rate',
                        default=0.000001)
    parser.add_argument('--Ti', type=int, help='for cosine annealing scheduler, epochs Ti', default=5)
    parser.add_argument('--Tm', type=int, help='for cosine annealing scheduler, epochs multiplier Tm', default=2)

    return parser.parse_args()


def main():
    args = parse_args()
    
    # 【关键修复】确保 LOCAL_RANK 环境变量正确设置
    if "LOCAL_RANK" not in os.environ:
        os.environ["LOCAL_RANK"] = str(args.local_rank)
    
    # 检查是否使用DDP
    use_ddp = False
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    args.local_rank = local_rank
    print(f"DEBUG: LOCAL_RANK: {local_rank}")

    
    if torch.cuda.device_count() > 1 and args.parallel:
        # 初始化DDP环境
        import torch.distributed as dist
        
        if not dist.is_initialized():
            dist.init_process_group(backend='nccl')
        
        world_size = dist.get_world_size()
        use_ddp = True
        
        # 设置当前设备
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        
        print(f"使用DDP训练，本地rank: {local_rank}, 总进程数: {world_size}")
    else:
        # 单卡训练
        use_gpu = torch.cuda.is_available()
        device = torch.device("cuda:0" if use_gpu else "cpu")
    
    # 只在主进程上设置日志和保存路径
    if not use_ddp or (use_ddp and local_rank == 0):
        np.random.seed(args.seed)
        cudnn.benchmark = True
        torch.manual_seed(args.seed)
        cudnn.enabled=True
        torch.cuda.manual_seed(args.seed)

        args.save = 'search-{}-{}'.format(args.save, time.strftime("%Y%m%d-%H%M%S"))
        args.save = os.path.join('final_exp/llvip', args.save)

        # 确保只在主进程上创建目录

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
        # 非主进程使用简单的logger
        logger = logging.getLogger()
        logger.setLevel(logging.WARNING)

    # searcher
    rgbt_searcher = S.RGBT_Searcher(args, device, logger)

    # search
    if not use_ddp or (use_ddp and local_rank == 0):
        logger.info("BM-NAS for RGBT Started.")
    
    start_time = time.time()
    best_acc, best_genotype = rgbt_searcher.search()
    time_elapsed = time.time() - start_time

    if not use_ddp or (use_ddp and local_rank == 0):
        logger.info("*" * 50)
        logger.info('Search complete in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))
        logger.info('Now listing best fusion_net genotype:')
        logger.info(best_genotype)

if __name__ == "__main__":
    main()
