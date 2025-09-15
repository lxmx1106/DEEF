import time
import numpy as np
from tqdm import tqdm
import torch
import torch.nn.functional as F
from utils_training.utils import flow2kps
from utils_training.evaluation import Evaluator

r'''
    loss function implementation from GLU-Net
    https://github.com/PruneTruong/GLU-Net
'''
"""
input_flow：输入的光流张量。
target_flow：目标光流张量。
sparse：布尔值，表示是否考虑稀疏光流。默认为True。
mean：布尔值，表示是否返回误差的平均值。默认为True。
sum：布尔值，表示是否返回误差的总和。默认为False。
"""
def EPE(input_flow, target_flow, sparse=True, mean=True, sum=False):#计算输入光流（input_flow）与目标光流（target_flow）之间的平均像素误差

    EPE_map = torch.norm(target_flow-input_flow, 2, 1)#计算输入光流与目标光流之间的欧几里得距离（L2范数），得到一个大小为(batch_size,)的张量EPE_map，其中每个元素表示对应位置的误差值
    batch_size = EPE_map.size(0)#批量大小（batch size
    if sparse:
        # invalid flow is defined with both flow coordinates to be exactly 0
        mask = (target_flow[:,0] == 0) & (target_flow[:,1] == 0)#创建一个掩码（mask），用于标记无效的光流。无效光流的定义是其两个坐标都为0

        EPE_map = EPE_map[~mask]#更新EPE_map，去除无效光流对应的误差值。
    if mean:
        return EPE_map.mean()#mean=True，则返回EPE_map的平均值
    elif sum:
        return EPE_map.sum()#sum为True，则返回EPE_map的总和
    else:
        return EPE_map.sum()/torch.sum(~mask)#EPE_map的总和除以非零元素的个数


def train_epoch(net,
                optimizer,
                train_loader,
                device,
                epoch,
                train_writer):
    n_iter = epoch*len(train_loader)#初始化迭代次数为当前轮数乘以训练数据加载器的长度
    
    net.train()#将神经网络设置为训练模式，以便进行梯度更新和反向传播
    running_total_loss = 0#初始化累计损失为0

    pbar = tqdm(enumerate(train_loader), total=len(train_loader))#创建一个进度条对象pbar，用于显示训练数据的加载进度。
    for i, mini_batch in pbar:#遍历训练数据加载器中的每个批次。
        optimizer.zero_grad()#将优化器的梯度缓存清零，以便进行新的梯度计算
        flow_gt = mini_batch['flow'].to(device)#将真实光流数据从CPU移动到GPU设备上。

        pred_flow = net(mini_batch['trg_img'].to(device),
                         mini_batch['src_img'].to(device))#使用神经网络模型net预测目标图像和源图像之间的光流
        
        Loss = EPE(pred_flow, flow_gt) #计算预测光流和真实光流之间的平均平方误差（End-Point Error，EPE）。
        Loss.backward()#计算损失函数关于网络参数的梯度。
        optimizer.step()#根据计算出的梯度更新网络参数。

        running_total_loss += Loss.item()# 将当前样本的损失值累加到累计损失中。
        train_writer.add_scalar('train_loss_per_iter', Loss.item(), n_iter)#当前样本的损失值写入TensorBoard日志。
        n_iter += 1# 更新迭代次数。
        pbar.set_description(
                'training: R_total_loss: %.3f/%.3f' % (running_total_loss / (i + 1), Loss.item()))# 更新进度条的描述信息，显示当前的总损失值和当前样本的损失值
    running_total_loss /= len(train_loader)#计算整个训练集的平均损失值。
    return running_total_loss


def validate_epoch(net,
                   val_loader,
                   device,
                   epoch):
    net.eval()
    running_total_loss = 0

    with torch.no_grad():#禁用梯度计算，节省内存并加速计算
        pbar = tqdm(enumerate(val_loader), total=len(val_loader))#创建一个进度条对象pbar，用于显示验证集加载器的进度。tqdm是一个快速、可扩展的Python进度条库
        pck_array = []#初始化一个空列表pck_array，用于存储每个样本的PCK
        batch =32
        for i, mini_batch in pbar:#遍历验证集加载器中的每个批次

            flow_gt = mini_batch['flow'].to(device)#真实光流数据从CPU移动到GPU设备上
            pred_flow = net(mini_batch['trg_img'].to(device),
                            mini_batch['src_img'].to(device))# 使用神经网络模型net预测目标图像和源图像之间的光流

            estimated_kps = flow2kps(mini_batch['trg_kps'].to(device), pred_flow, mini_batch['n_pts'].to(device))#使用预测的光流和目标关键点坐标，计算估计的关键点坐标

            if ('kps_ids' in mini_batch):
                length = len(mini_batch['kps_ids'])
                start = i * batch
                end = (i + 1) * batch

                if end > length:
                    end = length
                t = mini_batch['kps_ids'][start:end]
            else:
                t = 0

            eval_result = Evaluator.eval_kps_transfer(estimated_kps.cpu(), mini_batch, t)# 几何规则模块
            #eval_result = Evaluator.eval_kps_transfer(estimated_kps.cpu(), mini_batch)#使用评估器Evaluator对估计的关键点进行评估，并将结果存储在eval_result中
            
            Loss = EPE(pred_flow, flow_gt) #计算预测光流和真实光流之间的平均平方误差（End-Point Error，EPE）

            pck_array += eval_result['pck']# 将当前样本的PCK值添加到pck_array列表中

            running_total_loss += Loss.item()#将当前样本的损失值累加到running_total_loss变量中
            pbar.set_description(
                ' validation R_total_loss: %.3f/%.3f' % (running_total_loss / (i + 1), Loss.item()))#更新进度条的描述信息，显示当前的总损失值和当前样本的损失值
        mean_pck = sum(pck_array) / len(pck_array)#计算所有样本的PCK值的平均值，得到最终的PCK指标

    return running_total_loss / len(val_loader), mean_pck