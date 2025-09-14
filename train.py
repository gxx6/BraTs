import os
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter

from simple3DUnet import simple_uet_model
from dataloader import make_loader
from utils import get_cls_weights
from fit_epoch import fit_one_epoch
from LossHistory import LossHistoryEpoch


if __name__ == '__main__':

    # 批量大小
    batch_size = 2

    # 图片经过预处理后的通道数
    inchannels = 3

    # 类别数
    num_classes = 4

    # 学习率
    lr = 1e-4
    min_lr = lr * 0.01

    # 训练总轮数
    Epochs = 50

    #权值衰减，与adamW搭配
    weight_decay = 1e-4

    # 隔多少次循环保存一次
    save_period = 5

    #单次循环外，记录最佳模型权重的mean_dice
    best_box = {'best': -1.0}

    # 验证阶段是否开启autocast加速
    use_val_autocast = False

    # 是否开始fp16混合精度训练
    fp16 = False

    if fp16:
        from torch.cuda.amp import GradScaler
        scaler = GradScaler()
    else:
        scaler = None

    writer = SummaryWriter("./logs/tensorboard")  # 生成日志目录
    history = LossHistoryEpoch(save_dir="./logs/csv", tb_writer=writer)

    # 保存训练日志
    save_dir = 'logs'

    # 预处理后的训练集的图片路径
    train_img_dir = 'dataset/train/images'
    # 同上，这是标签路径
    train_mask_dir = 'dataset/train/masks'

    #这是所有图片的名称列表。例如0_image.npy 100_image_npy
    train_img_list = os.listdir(train_img_dir)

    # 这是所有标签的名称列表
    train_mask_list = os.listdir(train_mask_dir)

    # 加载验证集同上，
    val_img_dir = 'dataset/val/images'
    val_mask_dir = 'dataset/val/masks'

    val_img_list = os.listdir(val_img_dir)
    val_mask_list = os.listdir(val_mask_dir)


    train_gen, _= make_loader(train_img_dir,train_mask_dir, train_img_list,train_mask_list,batch_size,shuffle = False, num_workers = 4, pin_memory = True)
    val_gen,_ = make_loader(val_img_dir,val_mask_dir,val_img_list, val_mask_list,batch_size,shuffle = False, num_workers = 4, pin_memory = True)


    #####################################################################################
    # 定义当前训练的模型
    model = simple_uet_model(in_channels=inchannels, num_classes=num_classes)
    model._init_weights_kaiming_uniform()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    #####################################################################################
    # 定义优化器，调度器
    optimizer = AdamW(model.parameters(), lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer,T_max=Epochs,eta_min=min_lr)

    #####################################################################################
    # 训练和验证时，各个类别的权重参数
    print("正在分别计算cls_weights！")
    train_cls_weights = get_cls_weights('dataset/train')
    print("计算完成！")
    #####################################################################################
    for epoch in range(Epochs):

        train_per_epoch = len(train_img_list) // batch_size  # 一轮需要训练多少个循环
        val_per_epoch = len(val_img_list) // batch_size
        fit_one_epoch(model,train_gen,val_gen,optimizer,train_cls_weights,epoch,Epochs,save_period,save_dir,train_per_epoch,val_per_epoch,device,fp16,
                      scaler,history,best_box,use_val_autocast)
        scheduler.step()


