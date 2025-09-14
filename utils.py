import os.path

import numpy as np
import pandas as pd
import glob
import os
import torch.nn.functional as F
import torch


# 指的注意
def get_cls_weights(root_path,classes=(0,1,2,3),eps=1e-8):
    mask_dir = os.path.join(root_path,'masks')
    files = sorted(glob.glob(os.path.join(mask_dir,"*.npz")))

    cls_counts = {c: 0 for c in classes} # 字典推导式结果就是 {0:0,1:0,2:0,3:0}

    for fp in files:
        with np.load(fp, allow_pickle=False) as data:
            m = data['mask']
        vals, cnts = np.unique(m, return_counts=True)
        for v, c in zip(vals.tolist(), cnts.tolist()):
            if v in cls_counts:
                cls_counts[v] += c

    total = sum(cls_counts.values()) + eps
    C = len(classes)

    # 经典的 inverse-frequency：w_c = total / (C * count_c)
    weights = []
    for c in classes:
        wc = total / (C * (cls_counts[c] + eps))
        weights.append(wc)

    weights = np.array(weights, dtype=np.float32)

    # 可选：把背景权重设为 0（只在 Dice 里生效；CE 保持均衡）
    # weights[0] = 0.0

    # 归一化到和为 1，便于直觉（不是必须）
    weights = weights / (weights.sum() + eps)
    return weights


def DiceLoss(
    logits,                # (N, C, D, H, W) 或 (N, C, H, W)
    targets,               # (N, D, H, W) 或 (N, H, W) （整型 0..C-1）
    class_weights=None,    # (C,) 可选；建议背景给 0 或很小
    eps=1e-6,
    include_bg=False       # 是否把背景类纳入 Dice
):
    """
    稳健版多类 Dice：
      - 在函数内部对 logits 做 softmax（FP32）
      - one-hot 生成 target
      - 对 “pred_sum + targ_sum == 0” 的类（空类）不参与平均
      - 支持 class_weights，按有效类归一化
    """
    # 1) 统一维度: 支持 2D/3D
    assert logits.dim() in (4, 5), "logits must be (N,C,H,W) or (N,C,D,H,W)"
    N, C = logits.shape[:2]

    # 2) 概率（在 FP32 中做 softmax，更稳）
    probs = F.softmax(logits.float(), dim=1)  # (N,C,...)

    # 3) one-hot 标签
    if targets.ndim == probs.ndim - 1:
        # (N, ..., ) -> (N, ..., C)
        onehot = F.one_hot(targets.long(), num_classes=C)  # (N, ..., C)
        onehot = onehot.permute(0, -1, *range(1, onehot.ndim-1)).contiguous()  # (N,C,...)
    else:
        raise ValueError("targets shape must be (N, D, H, W) or (N, H, W) with class indices")

    # 4) 可选忽略背景
    ch_start = 0 if include_bg else 1
    probs   = probs[:, ch_start:, ...]     # (N, C', ...)
    onehot  = onehot[:, ch_start:, ...]    # (N, C', ...)
    C_eff   = probs.shape[1]

    # 5) 计算 per-class Dice（沿 N 和空间维度求和）
    reduce_dims = tuple(range(0, probs.ndim))  # sum over all dims → scalar per class? 不，我们先在类外求和
    # 实际上我们要在 batch 与空间维度上聚合，保留类维:
    sum_dims = (0, *range(2, probs.ndim))      # 聚合 N 与空间维，保留 channel 维
    inter    = (probs * onehot).sum(dim=sum_dims)           # (C',)
    pred_sum = probs.sum(dim=sum_dims)                      # (C',)
    targ_sum = onehot.sum(dim=sum_dims)                     # (C',)
    den      = pred_sum + targ_sum

    # 6) 忽略空类（den == 0），避免把它当成 dice=1 污染均值
    valid = den > 0
    dice_c = torch.zeros_like(inter)
    dice_c[valid] = (2 * inter[valid] + eps) / (den[valid] + eps)
    loss_c = 1.0 - dice_c  # (C',)

    # 7) 加权与平均（只在有效类上做归一化）
    if class_weights is not None:
        w = torch.as_tensor(class_weights, dtype=probs.dtype, device=probs.device)
        w = w[ch_start:]                     # 对齐去掉背景后的通道
        w = w * valid.to(w.dtype)            # 无效类权重置 0
        denom = w.sum().clamp_min(eps)
        loss = (loss_c * w).sum() / denom
    else:
        denom = valid.sum().clamp_min(1)     # 只对有效类计数
        loss = loss_c[valid].sum() / denom

    return loss


def FocalLoss(preds, targets, alpha=1.0, gamma=2.0, reduction="mean"):
    """
    preds: (N, C)  或  (N, C, D, H, W) —— logits (未 softmax)
    targets: (N,) 或 (N, D, H, W) —— 类别索引
    """
    # CrossEntropy 自带 softmax
    ce_loss = F.cross_entropy(preds, targets, reduction="none")

    # 取每个样本对应的概率 p_t
    pt = torch.exp(-ce_loss)

    focal_loss = alpha * (1 - pt) ** gamma * ce_loss

    if reduction == "mean":
        return focal_loss.mean()
    elif reduction == "sum":
        return focal_loss.sum()
    else:
        return focal_loss


def get_lr(optimizer):
    for param_group in optimizer.param_groups:
        return param_group['lr']
