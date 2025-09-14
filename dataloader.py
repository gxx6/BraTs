import os
import numpy as np
import torch
import torch.nn as nn


import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

def _stem(p):
    # 返回去掉扩展名后的文件名
    return os.path.splitext(os.path.basename(p))[0]

def _is_npz(p):
    return os.path.splitext(p)[1].lower() == ".npz"

class NPZSegDataset(Dataset):
    """
    读取 .npz 文件：
      - 图像存在键 "image": 形状 (C, H, W, D)
      - 标签存在键 "mask" : 形状 (H, W, D)
    输出：
      - image: (C, D, H, W)  float32
      - mask : (D, H, W)     int64
      - id   : 文件名（不含扩展名）
    """
    def __init__(
        self,
        img_dir,
        mask_dir,
        img_list=None,
        mask_list=None,
        sort_and_pair=True,
        zscore=False,          # 是否做简单 z-normalization（按通道）
        clip_percentile=None,  # 如 0.5：按分位裁剪，先裁剪再 zscore
        dtype_img=np.float32,
        dtype_mask=np.int64,
    ):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.zscore = zscore
        self.clip_percentile = clip_percentile
        self.dtype_img = dtype_img
        self.dtype_mask = dtype_mask

        # 收集文件列表
        if img_list is None:
            img_list = [f for f in os.listdir(img_dir) if _is_npz(f)]
        if mask_list is None:
            mask_list = [f for f in os.listdir(mask_dir) if _is_npz(f)]

        if sort_and_pair:
            # 用 stem（不含扩展名）做配对，避免排序不一致导致错位
            self.pairs = list(zip(img_list, mask_list))
        else:
            # 走并行列表（要求严格对齐）
            assert len(img_list) == len(mask_list), "img_list 与 mask_list 长度不一致"
            self.pairs = list(zip(img_list, mask_list))

        if len(self.pairs) == 0:
            raise RuntimeError("没有找到可配对的 .npz 文件，请检查目录或文件名。")

    def __len__(self):
        return len(self.pairs)

    def _preprocess_image(self, x):
        # x: (C, H, W, D) -> (C, D, H, W) 并做可选预处理
        x = np.transpose(x, (0, 3, 1, 2)).astype(self.dtype_img, copy=False)

        if self.clip_percentile is not None:
            # 对每个通道按分位裁剪
            p = float(self.clip_percentile)
            c, d, h, w = x.shape
            x_ = x.reshape(c, -1)
            lo = np.percentile(x_, p, axis=1, keepdims=True)
            hi = np.percentile(x_, 100.0 - p, axis=1, keepdims=True)
            x_ = np.clip(x_, lo, hi)
            x = x_.reshape(c, d, h, w)

        if self.zscore:
            # 按通道 z-score： (x - mean) / (std + 1e-6)
            c = x.shape[0]
            x_ = x.reshape(c, -1)
            mean = x_.mean(axis=1, keepdims=True)
            std  = x_.std(axis=1, keepdims=True)
            x_ = (x_ - mean) / (std + 1e-6)
            x = x_.reshape(*x.shape)

        return x

    def _preprocess_mask(self, m):
        # m: (H, W, D) -> (D, H, W)
        m = np.transpose(m, (2, 0, 1)).astype(self.dtype_mask, copy=False)
        return m

    def __getitem__(self, idx):
        img_name, mask_name = self.pairs[idx]
        img_path  = os.path.join(self.img_dir,  img_name)
        mask_path = os.path.join(self.mask_dir, mask_name)

        # 加载单个样本（懒加载，避免一次性读一大堆到内存）
        with np.load(img_path, allow_pickle=False) as data_img:
            if "image" not in data_img:
                raise KeyError(f"{img_path} 不含 'image' 键")
            x = data_img["image"]
        with np.load(mask_path, allow_pickle=False) as data_mask:
            if "mask" not in data_mask:
                raise KeyError(f"{mask_path} 不含 'mask' 键")
            m = data_mask["mask"]

        # 形状与类型处理
        if x.ndim != 4:
            raise ValueError(f"{img_path} 的 image 维度应为 (C,H,W,D)，实际 {x.shape}")
        if m.ndim != 3:
            raise ValueError(f"{mask_path} 的 mask 维度应为 (H,W,D)，实际 {m.shape}")

        x = self._preprocess_image(x)  # (C,D,H,W) float32
        m = self._preprocess_mask(m)   # (D,H,W)   int64

        case_id = _stem(img_name)  # 用图像 stem 作为 id（已确保配对）

        # 转成 tensor
        x = torch.from_numpy(x).float()
        m = torch.from_numpy(m).long()

        return x, m, case_id


def make_loader(
    img_dir, mask_dir,
    img_list=None, mask_list=None,
    batch_size=2, shuffle=False, num_workers=4, pin_memory=True
):
    ds = NPZSegDataset(
        img_dir=img_dir,
        mask_dir=mask_dir,
        img_list=img_list,
        mask_list=mask_list,
        sort_and_pair=True,
        zscore=False,            # 如需可改 True
        clip_percentile=None,    # 如需裁剪设为 0.5 或 1.0 等
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    return loader, ds


#下面是在测试imageLoader是否能正常工作
#################################################
# from matplotlib import pyplot as plt
# import random
#
# train_img_dir = 'E://BraTS2020/Input_data3Channels/cases/'
# train_mask_dir = 'E://BraTS2020/Input_data3Channels/masks/'
#
# train_img_list = os.listdir(train_img_dir)
# train_mask_list = os.listdir(train_mask_dir)
#
# batchsize = 2
#
# train_gen = imageLoader(train_img_dir,train_img_list,train_mask_dir,train_mask_list,batchsize)
#
# cases, masks = train_gen.__next__()
#
# img_num = np.random.randint(0, cases.shape[0] - 1)
# test_img = cases[img_num]
#
# test_mask = masks[img_num]
#
# n_slice = np.random.randint(0, test_mask.shape[2])
# plt.figure(figsize=(12, 8))
# plt.subplot(221)
#
# plt.imshow(test_img[:,:,n_slice,0], cmap='gray')
# plt.title('Image t2')
#
# plt.subplot(222)
# plt.imshow(test_img[:,:,n_slice,1], cmap='gray')
# plt.title('Image t1ce')
#
# plt.subplot(223)
# plt.imshow(test_img[:,:,n_slice,2], cmap='gray')
# plt.title('Image flare')
#
# plt.subplot(224)
# plt.imshow(test_mask[:,:,n_slice])
# plt.title('Mask')
# plt.show()
