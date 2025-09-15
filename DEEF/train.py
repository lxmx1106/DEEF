r'''
    modified training script of GLU-Net
    https://github.com/PruneTruong/GLU-Net
'''

import argparse
import os
import pickle
import random
import time
from os import path as osp

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from tensorboardX import SummaryWriter
from termcolor import colored
from torch.utils.data import DataLoader

from models.cats import CATs
import utils_training.optimize as optimize
from utils_training.evaluation_source import Evaluator
from utils_training.utils import parse_list, load_checkpoint, save_checkpoint, boolean_string
from data import download


if __name__ == "__main__":
    name = input("请输入文件夹名称：")
    # Argument parsing
    parser = argparse.ArgumentParser(description='CATs Training Script')
    # Paths
    parser.add_argument('--name_exp', type=str,
                        default=time.strftime('%Y_%m_%d_%H_%M')+"_"+name,#指定实验名称(默认为当前时间)
                        help='name of the experiment to save')
    parser.add_argument('--snapshots', type=str, default='./snapshots')#存储快照的路径,即为参数路径
    parser.add_argument('--pretrained', dest='pretrained', default=None,
                       help='path to pre-trained model')#预训练模型的路径(默认为None)。
    parser.add_argument('--start_epoch', type=int, default=-1,
                        help='start epoch')#起始epoch
    parser.add_argument('--epochs', type=int, default=100,
                        help='number of training epochs')#最大训练epoch数
    parser.add_argument('--batch-size', type=int, default=32,
                        help='training batch size')#训练的批大小
    parser.add_argument('--n_threads', type=int, default=32,
                        help='number of parallel threads for dataloaders')#数据加载的线程数
    parser.add_argument('--seed', type=int, default=2025,
                        help='Pseudo-RNG seed')#伪随机数生成器的种子
    parser.add_argument('--datapath', type=str, default='./Datasets_CATs')#指定数据集路径
    parser.add_argument('--benchmark', type=str, default='spair', choices=['pfpascal', 'spair'])#基准测试数据集
    parser.add_argument('--thres', type=str, default='auto', choices=['auto', 'img', 'bbox'])#阈值类型
    parser.add_argument('--alpha', type=float, default=0.1)#alpha参数值

    parser.add_argument('--momentum', type=float, default=0.9, metavar='M',
                        help='SGD momentum (default: 0.9)')#设置优化器的动量(momentum)
    parser.add_argument('--weight-decay', type=float, default=0.05,
                        help='weight decay (default: 0.05)')#权重衰减(weight decay)
    parser.add_argument('--lr', type=float, default=3e-5, metavar='LR',
                        help='learning rate (default: 3e-5)')#lr学习率
    parser.add_argument('--lr-backbone', type=float, default=3e-6, metavar='LR',
                        help='learning rate (default: 3e-6)')#backbone学习率
    parser.add_argument('--scheduler', type=str, default='step', choices=['step', 'cosine'])#学习率调度策略(step或cosine)
    parser.add_argument('--step', type=str, default='[70, 80, 90]')#step调度的里程碑
    parser.add_argument('--step_gamma', type=float, default=0.5)#步长gamma值。

    parser.add_argument('--feature-size', type=int, default=16)#设置CATs模型的特征大小
    parser.add_argument('--feature-proj-dim', type=int, default=128)#特征投影维数
    parser.add_argument('--depth', type=int, default=1)#Transformer深度
    parser.add_argument('--num-heads', type=int, default=6)#多头注意力头数
    parser.add_argument('--mlp-ratio', type=int, default=4)#MLP比率
    parser.add_argument('--hyperpixel', type=str, default='[0,8,20,21,26,28,29,30]')#超像素索引
    parser.add_argument('--freeze', type=boolean_string, nargs='?', const=True, default=False)#是否冻结backbone
    parser.add_argument('--augmentation', type=boolean_string, nargs='?', const=True, default=True)#是否进行数据增强

    # Seed  生成随机数
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Initialize Evaluator   初始化评估器
    Evaluator.initialize(args.benchmark, args.alpha) #命令行指定的基准测试数据集和alpha参数初始化Evaluator

    # Dataloader
    download.download_dataset(args.datapath, args.benchmark)#下载指定的基准测试数据集(如果尚未下载)
    train_dataset = download.load_dataset(args.benchmark, args.datapath, args.thres, device, 'trn', args.augmentation, args.feature_size)#根据命令行参数加载训练和验证数据集
    val_dataset = download.load_dataset(args.benchmark, args.datapath, args.thres, device, 'val', args.augmentation, args.feature_size)##根据命令行参数加载验证数据集
    train_dataloader = DataLoader(train_dataset,
        batch_size=args.batch_size,
        num_workers=args.n_threads,
        shuffle=True)#使用DataLoader创建训练数据加载器,以支持小批量、多线程数据加载以及数据混洗(训练时)。
    val_dataloader = DataLoader(val_dataset,
        batch_size=args.batch_size,
        num_workers=args.n_threads,
        shuffle=False)#使用DataLoader创建验证数据加载器,以支持小批量、多线程数据加载以及数据混洗(训练时)。

    # Model
    if args.freeze:#如果命令行参数指定冻结backbone,则打印提示信息
        print('Backbone frozen!')
    model = CATs(
        feature_size=args.feature_size, feature_proj_dim=args.feature_proj_dim,
        depth=args.depth, num_heads=args.num_heads, mlp_ratio=args.mlp_ratio,
        hyperpixel_ids=parse_list(args.hyperpixel), freeze=args.freeze)#根据命令行参数实例化一个CATs模型,5层
    param_model = [param for name, param in model.named_parameters() if 'feature_extraction' not in name]#将模型参数分为backbone参数和其他参数两部分,以方便设置不同的学习率
    param_backbone = [param for name, param in model.named_parameters() if 'feature_extraction' in name]#将模型参数分为backbone参数和其他参数两部分,以方便设置不同的学习率

    # Optimizer
    optimizer = optim.AdamW([{'params': param_model, 'lr': args.lr}, {'params': param_backbone, 'lr': args.lr_backbone}],
                weight_decay=args.weight_decay)

    # Scheduler 根据命令行参数指定的调度策略(cosine或step),创建相应的学习率调度器
    """ 如果是cosine策略,则使用CosineAnnealingLR调度器,其最大epoch数为args.epochs,最小学习率为1e-6;
        如果是step策略,则使用MultiStepLR调度器,其里程碑为args.step指定的epoch列表,gamma为args.step_gamma"""
    scheduler = \
        lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6, verbose=True)\
        if args.scheduler == 'cosine' else\
        lr_scheduler.MultiStepLR(optimizer, milestones=parse_list(args.step), gamma=args.step_gamma, verbose=True)

    if args.pretrained:#如果提供了预训练模型的路径,则使用load_checkpoint函数从该路径加载模型、优化器、调度器、起始epoch和最佳验证指标
        # reload from pre_trained_model
        model, optimizer, scheduler, start_epoch, best_val = load_checkpoint(model, optimizer, scheduler,
                                                                 filename=args.pretrained)
        # now individually transfer the optimizer parts...
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)#将优化器的张量状态转移到当前设备上
        cur_snapshot = os.path.basename(os.path.dirname(args.pretrained))
    else:
        if not os.path.isdir(args.snapshots):
            os.mkdir(args.snapshots)#如果没有提供预训练模型,则创建快照目录,将当前实验命名为args.name_exp,

        cur_snapshot = args.name_exp
        if not osp.isdir(osp.join(args.snapshots, cur_snapshot)):
            os.makedirs(osp.join(args.snapshots, cur_snapshot))

        with open(osp.join(args.snapshots, cur_snapshot, 'args.pkl'), 'wb') as f:
            pickle.dump(args, f)#在该目录下保存命令行参数

        best_val = 0    #将最佳验证指标初始化为0
        start_epoch = 0 #将起始epoch设置为0

    # create summary writer
    save_path=osp.join(args.snapshots, cur_snapshot)#创建TensorBoard的SummaryWriter对象,用于记录训练和测试的指标
    train_writer = SummaryWriter(os.path.join(save_path, 'train'))#保存在train子目录下
    test_writer = SummaryWriter(os.path.join(save_path, 'test'))#保存在test子目录下

    model = nn.DataParallel(model)#将模型封装为DataParallel模型(如果有多个GPU的话)
    model = model.to(device)#并将模型移动到指定的设备(CPU或GPU)上

    train_started = time.time()#记录训练开始的时间。

    for epoch in range(start_epoch, args.epochs):
        #scheduler.step(epoch)#调用调度器的step方法更新学习率
        train_loss = optimize.train_epoch(model,
                                 optimizer,
                                 train_dataloader,
                                 device,
                                 epoch,
                                 train_writer)#调用train_epoch函数进行一个epoch的训练,并记录训练损失
        train_writer.add_scalar('train loss', train_loss, epoch)#将训练损失写入TensorBoard
        train_writer.add_scalar('learning_rate', scheduler.get_lr()[0], epoch)#将基础写入TensorBoard
        train_writer.add_scalar('learning_rate_backbone', scheduler.get_lr()[1], epoch)#将backbone的学习率写入TensorBoard
        print(colored('==> ', 'green') + 'Train average loss:', train_loss)

        val_loss_grid, val_mean_pck = optimize.validate_epoch(model,
                                                       val_dataloader,
                                                       device,
                                                       epoch=epoch)#调用validate_epoch函数在验证集上评估模型,获取平均网格损失和PCK指标
        print(colored('==> ', 'blue') + 'Val average grid loss :',
              val_loss_grid)
        print('mean PCK is {}'.format(val_mean_pck))#将验证指标打印出来
        print(colored('==> ', 'blue') + 'epoch :', epoch + 1)
        test_writer.add_scalar('mean PCK', val_mean_pck, epoch)#将验证指标,写入TensorBoard
        test_writer.add_scalar('val loss', val_loss_grid, epoch)

        #比较当前PCK指标和历史最佳, 如果更好则保存当前模型为最佳模型
        is_best = val_mean_pck > best_val
        best_val = max(val_mean_pck, best_val)
        save_checkpoint({'epoch': epoch + 1,
                         'state_dict': model.module.state_dict(),
                         'optimizer': optimizer.state_dict(),
                         'scheduler': scheduler.state_dict(),
                         'best_loss': best_val},
                        is_best, save_path, 'epoch_{}.pth'.format(epoch + 1))
        scheduler.step()  # 调用调度器的step方法更新学习率

    print(args.seed, 'Training took:', time.time()-train_started, 'seconds')
