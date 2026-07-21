import torch
import numpy as np
import torch.nn as nn
from torch.autograd import Variable

def _concat(xs):
    return torch.cat([x.view(-1) for x in xs])

class Architect(object):
    def __init__(self, model, args, criterion, optimizer):
        self.network_weight_decay = args.weight_decay
        self.criterion = criterion
        self.model = model
        self.optimizer = optimizer
        self.args = args
    
    def log_learning_rate(self, logger):
        for param_group in self.optimizer.param_groups:
            logger.info("Architecture Learning Rate: {}".format(param_group['lr']))
            break
    
    def step(self, input_valid, target_valid, logger):
        self.optimizer.zero_grad()
        self._backward_step(input_valid, target_valid)
        self.optimizer.step()

    def _backward_step(self, input_valid, target_valid):
        # 获取真实的模型（处理 DataParallel 包装的情况）
        model = self.model.module if self.args.parallel else self.model

        logits = model(input_valid)

        # 处理 DataParallel 包装的情况，获取真实的 criterion
        if self.args.parallel and hasattr(model, 'criterion'):
            loss = model.criterion(logits, target_valid)
        else:
            loss = self.criterion(logits, target_valid)

        # 【修复】如果损失是元组（如 YOLO 检测任务），取第一个元素作为损失值
        if isinstance(loss, tuple):
            loss = loss[0]

        # 确保 loss 是标量
        if loss.dim() > 0:
            loss = loss.sum()

        loss.backward()
        # 【修复】如果损失是元组（如 YOLO 检测任务），取第一个元素作为损失值
        # if isinstance(loss, tuple):
        #     loss = loss[0]
        # loss = loss.sum()
        # loss.backward()