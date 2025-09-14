import torch
from tqdm import tqdm
from utils import DiceLoss, FocalLoss, get_lr
from  torch.nn.utils import clip_grad_norm_
from LossHistory import LossHistoryEpoch
from utils_metrics import evaluate_epoch_mean
from torch.cuda.amp import autocast
import os


# ---- helpers: 仅 Dice 的二值化与计算 ----
def _split_regions(labels):  # labels ∈ {0,1,2,3}
    WT = (labels > 0)
    TC = (labels == 1) | (labels == 3)
    ET = (labels == 3)
    return WT, TC, ET


def _dice_bin(p, t, eps=1e-6):
    inter = (p & t).sum().item()
    den = p.sum().item() + t.sum().item()
    return (2 * inter + eps) / (den + eps)
def fit_one_epoch(model, train_gen, val_gen, optimizer, cls_weights, cur_epoch,
                  Epoch, save_period, save_dir, epoch_step, epoch_step_val, device, fp16 = False, scaler = None,
                  history=None, best_score_container=None,use_val_autocast=True):  # 验证阶段也可开启 autocast 提速
    total_train_loss = 0
    last_grad_norm = None

    cls_weights = torch.from_numpy(cls_weights).float().to(device)
    # 将模型移到cuda上
    model.to(device)
    model.train()
    print('\nStart Train')
    pbar = tqdm(total=epoch_step, desc=f'Epoch {cur_epoch + 1}/{Epoch}', postfix=dict, mininterval=0.3)
    for iteration, batch in enumerate(train_gen):
        if iteration >= epoch_step:
            break

        images, masks,_ = batch
        images = images.to(device)
        masks = masks.to(device)
        cls_weights = cls_weights.to(device)

        optimizer.zero_grad()  # 梯度清零

        if not fp16:
            preds = model(images)
            dice_loss = DiceLoss(preds, masks, cls_weights)
            focal_loss = FocalLoss(preds, masks)
            loss = dice_loss + 1.0 * focal_loss
            loss.backward()
            last_grad_norm = clip_grad_norm_(model.parameters(), max_norm=12.0)
            optimizer.step()
        else:
            scaler = torch.cuda.amp.GradScaler()  # 初始化缩放器
            with torch.cuda.amp.autocast(dtype=torch.float16):
                preds = model(images)
                dice_loss = DiceLoss(preds, masks, cls_weights)
                focal_loss = FocalLoss(preds, masks)
                loss = dice_loss + 0.5 * focal_loss
                scaler.scale(loss).backward() # 放大loss
                scaler.unscale_(optimizer) # 缩小梯度
                last_grad_norm = clip_grad_norm_(model.parameters(), max_norm=12.0) # 梯度剪裁
                scaler.step(optimizer) # 更新参数
                scaler.update()

        total_train_loss += loss.item()
        pbar.set_postfix(**{'train_loss': total_train_loss / (iteration + 1),
                            'lr': get_lr(optimizer)})
        pbar.update(1)
    pbar.close()
    train_loss_avg = total_train_loss / max(1, epoch_step)

    print("\nFinish Train")
    print("\nStart Validation")
    pbar = tqdm(total=epoch_step_val, desc=f'Epoch {cur_epoch + 1}/{Epoch}', postfix=dict, mininterval=0.3)
    model.eval()
    val_total_loss = 0
    dice_wt_list, dice_tc_list, dice_et_list = [], [], []

    for iteration, batch in enumerate(val_gen):
        if iteration >= epoch_step_val:
            break
        images, masks, _ = batch
        with torch.no_grad():

            images = images.to(device)
            masks = masks.to(device)

            # 可选的 autocast（推理更快）
            if use_val_autocast:
                with autocast(dtype=torch.float16):
                    preds = model(images)
            else:
                preds = model(images)

            dice_loss_val = DiceLoss(preds, masks, cls_weights)
            focal_loss_val = FocalLoss(preds, masks)
            val_loss = dice_loss_val + 0.5 * focal_loss_val

            val_total_loss += val_loss.item()
            # Dice (WT/TC/ET)
            pred_labels = torch.argmax(preds, dim=1)  # (B,D,H,W)
            if masks.dim() == pred_labels.dim() + 1 and masks.size(1) == 1:
                masks_eval = masks[:, 0]
            else:
                masks_eval = masks

            for b in range(pred_labels.size(0)):
                pl = pred_labels[b]
                tl = masks_eval[b]
                WT_p, TC_p, ET_p = _split_regions(pl)
                WT_t, TC_t, ET_t = _split_regions(tl)
                dice_wt_list.append(_dice_bin(WT_p, WT_t))
                dice_tc_list.append(_dice_bin(TC_p, TC_t))
                dice_et_list.append(_dice_bin(ET_p, ET_t))


        pbar.set_postfix(**{'val_loss': val_total_loss / (iteration + 1),
                            'lr': get_lr(optimizer)})
        pbar.update(1)

    pbar.close()
    print("\nFinish Validtion")

    val_loss_avg = val_total_loss / max(1, epoch_step_val)
    val_stats_light = {
        'WT_dice': sum(dice_wt_list) / len(dice_wt_list) if dice_wt_list else float('nan'),
        'TC_dice': sum(dice_tc_list) / len(dice_tc_list) if dice_tc_list else float('nan'),
        'ET_dice': sum(dice_et_list) / len(dice_et_list) if dice_et_list else float('nan'),
    }
    # —— 选优（按 Dice 均值）——
    mean_dice = sum(val_stats_light.values()) / 3.0 # 根据mean_dice来决定当前是否是最佳模型
    is_best = False # 方便日志记录当前轮是否是最佳模型
    if best_score_container is not None:
        if mean_dice > best_score_container.get('best', -1e9):
            best_score_container['best'] = mean_dice
            is_best = True
            torch.save(model.state_dict(), os.path.join(save_dir, 'best_epoch_weights.pth'))
        # —— 周期保存 + 最近 ——
    # 间隔多少轮就保存一下权重参数
    if (cur_epoch + 1) % max(1, save_period) == 0:
        os.makedirs(save_dir, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(save_dir, f'epoch_{cur_epoch + 1}.pth'))

    # 这里每次都把当前权重参数都保存成last_epoch_weights
    os.makedirs(save_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(save_dir, 'last_epoch_weights.pth'))

    amp_scale = scaler.get_scale() if fp16 else None# 缩放尺度
    history.log_epoch(epoch=cur_epoch + 1,train_loss=train_loss_avg,val_loss=val_loss_avg, stats=val_stats_light,  # 这里只有 Dice 三项,
    lr=get_lr(optimizer),
    grad_norm = last_grad_norm, #梯度剪裁中L2范数的大小
    amp_scale = amp_scale,
    is_best = is_best # 这轮的参数是否是最佳权重参数
    )

    print('Epoch:' + str(cur_epoch + 1) + '/' + str(Epoch))
    print('Total Loss: %.3f || Val Loss: %.3f' % (total_train_loss / epoch_step, val_total_loss / epoch_step_val))
    print(f'| Dice(WT/TC/ET)=({val_stats_light["WT_dice"]:.3f}/{val_stats_light["TC_dice"]:.3f}/{val_stats_light["ET_dice"]:.3f})')
