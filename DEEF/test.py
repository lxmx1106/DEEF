r'''
    modified test script of GLU-Net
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
from utils_training.evaluation import Evaluator
from utils_training.utils import parse_list, log_args, load_checkpoint, save_checkpoint, boolean_string
from data import download



if __name__ == "__main__":
    # Argument parsing
    parser = argparse.ArgumentParser(description='CATs Test Script')#创建一个ArgumentParser对象,用于解析命令行参数
    # Paths
    parser.add_argument('--name_exp', type=str,default=time.strftime('%Y_%m_%d_%H_%M'),help='name of the experiment to save')#指定实验名称(默认为当前时间)
    parser.add_argument('--snapshots', type=str, default='./eval')#存储快照的路径,快照是指在训练过程中,定期保存模型的当前参数(权重)状态的文件
    parser.add_argument('--pretrained', dest='pretrained', help='path to pre-trained model',default="Datasets_CATs/spair")#预训练模型的路径。

    parser.add_argument('--batch-size', type=int, default=32, help='training batch size')#设置训练的批大小
    parser.add_argument('--n_threads', type=int, default=0, help='number of parallel threads for dataloaders')#数据加载的线程数
    parser.add_argument('--seed', type=int, default=2021,help='Pseudo-RNG seed')#伪随机数生成器的种子。
                        
    #parser.add_argument('--datapath', type=str, default='../Datasets_CATs')
    parser.add_argument('--datapath', type=str, default='DataPath')#指定数据集路径
    parser.add_argument('--benchmark', type=str, choices=['pfpascal', 'spair', 'pfwillow'],default='spair')#基准测试数据集
    parser.add_argument('--thres', type=str, default='bbox', choices=['auto', 'img', 'bbox'])#阈值类型
    parser.add_argument('--alpha', type=float, default=0.1)#alpha参数值

    # Seed
    args = parser.parse_args()#解析命令行参数并将其存储在args中
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")#检测是否有可用的CUDA设备
    print(device)

    # Initialize Evaluator  初始化评估器
    Evaluator.initialize(args.benchmark, args.alpha)
    
    with open(osp.join(args.pretrained, 'args.pkl'), 'rb') as f:
        args_model = pickle.load(f)#使用命令行指定的基准测试数据集和alpha参数初始化Evaluator
    log_args(args_model)#使用log_args函数记录这些参数配置
    
    # Dataloader
    download.download_dataset(args.datapath, args.benchmark)#下载指定的基准测试数据集(如果尚未下载)
    test_dataset = download.load_dataset(args.benchmark, args.datapath, args.thres, device, 'test', False, args_model.feature_size)#根据命令行参数加载测试数据集
    test_dataloader = DataLoader(test_dataset,
        batch_size=args.batch_size,
        num_workers=args.n_threads,
        shuffle=False)#使用DataLoader创建测试数据加载器,以支持小批量和多线程数据加载

    # Model
    model = CATs(
        feature_size=args_model.feature_size, feature_proj_dim=args_model.feature_proj_dim,
        depth=args_model.depth, num_heads=args_model.num_heads, mlp_ratio=args_model.mlp_ratio,
        hyperpixel_ids=parse_list(args_model.hyperpixel), freeze=True)#从args_model中读取的参数配置,实例化一个CATs模型

    if args.pretrained:
        checkpoint = torch.load(osp.join(args.pretrained, 'model_best.pth'))
        model.load_state_dict(checkpoint['state_dict'])#如果提供了预训练模型的路径,就从该路径加载最佳检查点,并将模型参数加载到新实例化的模型中
    else:
        raise NotImplementedError()#否则抛出NotImplementedError异常
    # create summary writer

    model = nn.DataParallel(model)#将模型封装为DataParallel模型(如果有多个GPU的话)
    model = model.to(device)#将模型移动到指定的设备(CPU或GPU)上

    train_started = time.time()#记录开始测试的时间

    val_loss_grid, val_mean_pck = optimize.validate_epoch(model,
                                                    test_dataloader,
                                                    device,
                                                    epoch=0)#使用validate_epoch函数在测试数据集上评估模型,获取网格损失和平均PCK值
    print(colored('==> ', 'blue') + 'Test average grid loss :',
            val_loss_grid)
    print('mean PCK is {}'.format(val_mean_pck))

    print(args.seed, 'Test took:', time.time()-train_started, 'seconds')
