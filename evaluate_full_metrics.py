# evaluate_full_metrics.py
import os, math, csv, argparse
import torch
from torch.utils.data import DataLoader

from dataloader import make_loader
# 你自己的数据集/模型导入

from simple3DUnet import simple_uet_model



def split_regions(labels):  # labels ∈ {0,1,2,3}
    WT = (labels > 0)
    TC = (labels == 1) | (labels == 3)
    ET = (labels == 3)
    return WT, TC, ET

def dice_bin(p, t, eps=1e-6):
    inter = (p & t).sum().item()
    den = p.sum().item() + t.sum().item()
    return (2*inter + eps) / (den + eps)

def precision_bin(p, t, eps=1e-6):
    tp = (p & t).sum().item()
    fp = (p & ~t).sum().item()
    return (tp + eps) / (tp + fp + eps)

def recall_bin(p, t, eps=1e-6):
    tp = (p & t).sum().item()
    fn = (~p & t).sum().item()
    return (tp + eps) / (tp + fn + eps)

def hd95_binary(pred, true, spacing=(1.0,1.0,1.0)):
    try:
        from surface_distance import metrics as sd_metrics
    except ImportError:
        return float('nan')
    p = pred.cpu().numpy().astype(bool)
    t = true.cpu().numpy().astype(bool)
    if p.sum() == 0 and t.sum() == 0:
        return 0.0
    if p.sum() == 0 or t.sum() == 0:
        return float('inf')
    sds = sd_metrics.compute_surface_distances(t, p, spacing_mm=spacing)
    return float(sd_metrics.compute_robust_hausdorff(sds, 95))

@torch.no_grad()
def run_eval(model, loader, device, spacing=(1.0,1.0,1.0), compute_hd95=True, save_csv="full_eval.csv"):
    model.eval()
    agg = {k: [] for k in [
        "WT_dice","TC_dice","ET_dice",
        "WT_precision","TC_precision","ET_precision",
        "WT_recall","TC_recall","ET_recall",
        "WT_vol_err","TC_vol_err","ET_vol_err",
        "WT_hd95","TC_hd95","ET_hd95"
    ]}

    with open(save_csv, 'w', newline='') as f:
        w = csv.writer(f)
        header = ["case_id"]
        for r in ["WT","TC","ET"]:
            header += [f"{r}_dice", f"{r}_precision", f"{r}_recall", f"{r}_vol_pred", f"{r}_vol_true", f"{r}_vol_err%"]
            header += [f"{r}_hd95"]
        w.writerow(header)
        for batch in loader:
            # 期望 batch: (cases, labels, case_ids)
            images, labels, case_ids = batch
            images = images.to(device, non_blocking=True) # 原始影像
            labels = labels.to(device, non_blocking=True) # 标签

            preds = model(images) # 预测
            pred_labels = torch.argmax(preds, dim=1) # 取最大概率的下标
            for b in range(pred_labels.size(0)): # 分批次计算
                case_id = case_ids[b] if isinstance(case_ids, (list, tuple)) else f"case_{b}"
                pl = pred_labels[b]; tl = labels[b]
                WT_p, TC_p, ET_p = split_regions(pl)
                WT_t, TC_t, ET_t = split_regions(tl)

                row = [case_id]
                for name, p, t in [("WT", WT_p, WT_t), ("TC", TC_p, TC_t), ("ET", ET_p, ET_t)]:
                    d  = dice_bin(p, t)
                    pr = precision_bin(p, t)
                    rc = recall_bin(p, t)

                    voxel_vol = float(spacing[0] * spacing[1] * spacing[2])
                    vp = p.sum().item() * voxel_vol
                    vt = t.sum().item() * voxel_vol
                    if vt == 0 and vp == 0:
                        ve = float('nan')  # 两者都空：不算误差
                    elif vt == 0 and vp > 0:
                        ve = float('inf')  # 只有预测有：过检
                    else:
                        ve = (vp - vt) / vt * 100.0

                    row += [d, pr, rc, vp, vt, ve]

                    agg[f"{name}_dice"].append(d)
                    agg[f"{name}_precision"].append(pr)
                    agg[f"{name}_recall"].append(rc)
                    agg[f"{name}_vol_err"].append(abs(ve))

                    hd = hd95_binary(p, t, spacing) if compute_hd95 else float('nan')
                    row += [hd]
                    if not (math.isnan(hd) or math.isinf(hd)):
                        agg[f"{name}_hd95"].append(hd)

                w.writerow(row)

    mean_stats = {k: (sum(v)/len(v) if len(v)>0 else float('nan')) for k, v in agg.items()}
    return mean_stats

if __name__ == "__main__":
    args = {
        "ckpt": "logs/best_epoch_weights.pth",
        "spacing": [1.0, 1.0, 1.0], # 这里的体素物理尺寸就是1.0，因为在数据预处理中，已经把原始影像和标签都重采样到了1.0
        "compute_hd95": True,
        "csv": "eval_results.csv"
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载验证集同上，
    val_img_dir = 'dataset/val/images'
    val_mask_dir = 'dataset/val/masks'

    val_img_list = sorted(os.listdir(val_img_dir))
    val_mask_list = sorted(os.listdir(val_mask_dir))
    val_gen, _ = make_loader(val_img_dir, val_mask_dir, val_img_list, val_mask_list, batch_size=2, shuffle = False, num_workers = 0, pin_memory = True)
    model = simple_uet_model(in_channels=3,num_classes=4)

    model.load_state_dict(torch.load(args['ckpt'], map_location="cpu"))
    model.to(device)
    img_list = [img.split('.')[0] for img in val_img_list]
    mean_stats = run_eval(model, val_gen, device, spacing=tuple(args['spacing']),
                          compute_hd95=args['compute_hd95'], save_csv=args['csv'])
    print("Mean stats:", mean_stats)
