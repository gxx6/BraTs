import glob
import os
import shutil

import numpy as np
import random
import nibabel as nib
import splitfolders
from scipy.ndimage import zoom

MODS = ["_t2", "_t1ce", "_flair"]  # 使用三模态
TARGET_SPACING = (1.0, 1.0, 1.0)  # 也可设为 (1.0,1.0,1.5)
CROP_SIZE = (128, 128, 128)
SEED = 1337
random.seed(SEED)

def normalize_nonzero(x: np.ndarray) -> np.ndarray: # z-score 将数据转换为均值为0，标准差为1的分布，来标准化数据
    m = x > 0 # 生成一个掩码矩阵，其中大于0的元素为true，小于0的为false
    if m.sum() == 0: # 如果掩码矩阵中没有大于0的元素，全为负，就返回一个shape相同，但是值全为0的矩阵
        return np.zeros_like(x, dtype=np.float32)
    v = x[m].astype(np.float32)
    mean, std = v.mean(), v.std() # 求均值和标准差
    y = np.zeros_like(x, dtype=np.float32) # 辅助矩阵
    y[m] = (x[m] - mean) / (std + 1e-8) # 减去均值，除以标准差
    return y


def resample_to_spacing(vol: np.ndarray, src_spacing, tgt_spacing, is_label=False):
    # 物理厚度是不变的，如果当前影像数据已经出现了单个体素在某一方向的长度超过了1mm，那么我就重置为1mm，但是为了保证物理厚度不变，所以我增加了每个体素的个数
    # 但是增加体素涉及到多种插值方式，如果MRI图像，那么可以使用平滑插值，常用三次样条，如果是标签掩码，因为标签是离散值，0 1 2 4，如果继续用平滑插值， 会出现1.7， 2.3就只能用最近邻插值
    factors = tuple(s / t for s, t in zip(src_spacing, tgt_spacing))
    order = 0 if is_label else 3
    return zoom(vol, factors, order=order)


def tight_crop(img4d: np.ndarray, mask: np.ndarray, crop_size):
    # img4d: (C,H,W,D), mask: (H,W,D)
    if mask is None:
        mask = np.any(img4d != 0, axis=0).astype(np.uint8)
    m = mask > 0 # 标签图的掩码图
    if m.sum() == 0: # 没有其他类别，全是背景类
        # 无前景时采用 center-crop
        H, W, D = mask.shape
        ch, cw, cd = crop_size
        sy = max((H - ch) // 2, 0)
        sx = max((W - cw) // 2, 0)
        sz = max((D - cd) // 2, 0)
        return img4d[:, sy:sy + ch, sx:sx + cw, sz:sz + cd], mask[sy:sy + ch, sx:sx + cw, sz:sz + cd] # 这种裁剪方式就是居中裁出128*128*128
    # 下面的裁剪方式我就看不懂了，暂时不想看
    coords = np.array(np.nonzero(m))
    minc = coords.min(1);
    maxc = coords.max(1) + 1
    # 在前景盒子基础上扩展到固定 crop_size，并限制在图像范围内
    H, W, D = mask.shape
    ch, cw, cd = crop_size

    def center_pad(a, b, L, need):
        c = (a + b) // 2
        s = max(0, min(L - need, c - need // 2))
        return s, s + need

    y0, y1 = center_pad(minc[0], maxc[0], H, ch)
    x0, x1 = center_pad(minc[1], maxc[1], W, cw)
    z0, z1 = center_pad(minc[2], maxc[2], D, cd)
    img = img4d[:, y0:y1, x0:x1, z0:z1]
    msk = mask[y0:y1, x0:x1, z0:z1]
    # 如原图不足，做对称 pad
    pad_y = max(0, ch - img.shape[1]);
    pad_x = max(0, cw - img.shape[2]);
    pad_z = max(0, cd - img.shape[3])
    if pad_y or pad_x or pad_z:
        pad_cfg = ((0, 0),
                   (pad_y // 2, pad_y - pad_y // 2),
                   (pad_x // 2, pad_x - pad_x // 2),
                   (pad_z // 2, pad_z - pad_z // 2))
        img = np.pad(img, pad_cfg, mode='constant')
        msk = np.pad(msk, (pad_cfg[1], pad_cfg[2], pad_cfg[3]), mode='constant')
    return img, msk


def load_case_modalities(case_dir):
    # 根据病例 ID 组装四个路径；支持 .nii 与 .nii.gz
    def find_one(pattern):
        # MRI影像文件的后缀名一般为.nii或者.nii.gz，所这一步是搜索当前目前下所有和.nii或者.nii.gz的文件，然后返回第一个
        files = glob.glob(pattern) + glob.glob(pattern + ".gz") # glob.glob()获取符合指定规则下的所有文件
        return files[0] if files else None

    case_id = os.path.basename(case_dir.rstrip("/")) # os.path.basename 获取当前路径的最后一层目录名称这里就是BraTS20_Training_00x
    paths = []
    for m in MODS:
        p = find_one(os.path.join(case_dir, case_id + m + ".nii"))
        if p is None:
            return None
        paths.append(p)
    seg = find_one(os.path.join(case_dir, case_id + "_seg.nii"))
    return case_id, paths, seg

def remap_seg(seg):
    seg = seg.astype(np.uint8)
    seg[seg == 4] = 3   # 0,1,2,3
    return seg

def process_case(case_dir, out_img_dir, out_mask_dir):
    item = load_case_modalities(case_dir) # 所以这里的item包含了三个变量，第一个当前病例的id, 第二个就是当前病例下的所需模态的文件，一共是三个，分别是t1ce, t2, flair,第三个变量就是当前病例的标签文件
    if item is None:
        return False
    case_id, mod_paths, seg_path = item

    imgs = []
    for p in mod_paths:
        n = nib.load(p)
        x = n.get_fdata(dtype=np.float32)
        # 一般在导入.nii文件时，得到是一个仿射矩阵affine，也就是一般看到的矩阵信息，.header.get_zooms()能提取体素的实际物理尺寸，一般我们希望一个体素在x，y，z方向都是1,1,1
        # 所以我们在这里要将当前影像的体素的实际物理尺寸与（1.0,1.0,1.0）进行误差计算，如果大于1e-3，就要设置为TARGET_SPACING
        src_sp = n.header.get_zooms()[:3]
        if any(abs(a - b) > 1e-3 for a, b in zip(src_sp, TARGET_SPACING)):
            x = resample_to_spacing(x, src_sp, TARGET_SPACING, is_label=False)
        x = normalize_nonzero(x)  # z-score正则化 ，归一化在重采样后面
        imgs.append(x)

    if seg_path is not None:
        seg_n = nib.load(seg_path)
        seg = seg_n.get_fdata(dtype=np.float32)
        seg = remap_seg(seg)  # 将标签4改为标签3，因为标签3缺失了
        src_sp = seg_n.header.get_zooms()[:3]
        if any(abs(a - b) > 1e-3 for a, b in zip(src_sp, TARGET_SPACING)):
            seg = resample_to_spacing(seg, src_sp, TARGET_SPACING, is_label=True)
    else:
        seg = None

    img4d = np.stack(imgs, axis=0)  # (C,H,W,D)
    img4d, seg = tight_crop(img4d, seg, CROP_SIZE)

    # 统计前景比例（更稳的写法）
    uniques, counts = np.unique(seg, return_counts=True)
    zero_ratio = counts[uniques == 0][0] / counts.sum()
    # 不建议整个病例丢弃；若坚持过滤，可用：
    # if zero_ratio >= 0.99: return False

    # 保存（压缩），并保留 meta 信息以 npz
    np.savez_compressed(os.path.join(out_img_dir, f"{case_id}_img.npz"),
                        image=img4d.astype(np.float32), spacing=np.array(TARGET_SPACING, dtype=np.float32))
    if out_mask_dir is not None:
        np.savez_compressed(os.path.join(out_mask_dir, f"{case_id}_mask.npz"),
                            mask=seg.astype(np.uint8), spacing=np.array(TARGET_SPACING, dtype=np.float32))
    return True

def split_by_case_id(all_ids, val_ratio=0.25):
    random.shuffle(all_ids)
    n_val = int(len(all_ids) * val_ratio)
    return set(all_ids[:n_val]), set(all_ids[n_val:])



if __name__ == "__main__":

    ROOT = r"E:\BraTS2020\MICCAI_BraTS2020_TrainingData"
    OUT_IMG = r"E:\BraTS2020\Input_data3Channels\images"
    OUT_MSK = r"E:\BraTS2020\Input_data3Channels\masks"
    os.makedirs(OUT_IMG, exist_ok=True)
    os.makedirs(OUT_MSK, exist_ok=True)

    # 遍历病例目录（BraTS 每个病例一个文件夹）
    case_dirs = sorted([p for p in glob.glob(os.path.join(ROOT, "*")) if os.path.isdir(p)])

    ok_ids = []
    for d in case_dirs:
        ok = process_case(d, OUT_IMG, OUT_MSK)
        if ok:
            ok_ids.append(os.path.basename(d))

    # 基于病例 ID 划分，保证配对不被打散
    val_ids, train_ids = split_by_case_id(ok_ids, val_ratio=0.25)
    train_dst_images = 'dataset/train/images'
    train_dst_masks = 'dataset/train/masks'
    val_dst_image = 'dataset/val/images'
    val_dst_masks = 'dataset/val/masks'

    os.makedirs(train_dst_images, exist_ok=True)
    os.makedirs(train_dst_masks, exist_ok=True)
    os.makedirs(val_dst_image, exist_ok=True)
    os.makedirs(val_dst_masks, exist_ok=True)

    for names in train_ids:
        shutil.copy(os.path.join(OUT_IMG,names + '_img.npz'),train_dst_images)
        shutil.copy(os.path.join(OUT_MSK, names + '_mask.npz'), train_dst_masks)
    for names in val_ids:
        shutil.copy(os.path.join(OUT_IMG,names + '_img.npz'),val_dst_image)
        shutil.copy(os.path.join(OUT_MSK, names + '_mask.npz'), val_dst_masks)

# ROOT = r"E:\BraTS2020\MICCAI_BraTS2020_ValidationData"
# OUT_IMG = "dataset/test/images"
#
# case_dirs = sorted([p for p in glob.glob(os.path.join(ROOT, "*")) if os.path.isdir(p)])
# ok_ids = []
# for d in case_dirs:
#     ok = process_case(d, OUT_IMG, None)
#     if ok:
#         ok_ids.append(os.path.basename(d))
