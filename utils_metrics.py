# metrics_epoch.py
import math
import numpy as np
import torch
import torch.nn.functional as F

# —— 基本二值指标 ——
def _dice_bin(p, t, eps=1e-6):
    inter = (p & t).sum().item()
    den = p.sum().item() + t.sum().item()
    return (2*inter + eps) / (den + eps)

def _precision_bin(p, t, eps=1e-6):
    tp = (p & t).sum().item()
    fp = (p & ~t).sum().item()
    return (tp + eps) / (tp + fp + eps)

def _recall_bin(p, t, eps=1e-6):
    tp = (p & t).sum().item()
    fn = (~p & t).sum().item()
    return (tp + eps) / (tp + fn + eps)

def _split_regions(labels):  # labels ∈ {0,1,2,3}
    WT = (labels > 0)
    TC = (labels == 1) | (labels == 3)
    ET = (labels == 3)
    return WT, TC, ET

# —— 可选：HD95（慢）——
def _hd95_binary(pred, true, spacing=(1.0,1.0,1.0)):
    try:
        from surface_distance import metrics as sd_metrics
    except ImportError:
        return float('nan')  # 未安装则返回 NaN
    p = pred.cpu().numpy().astype(bool)
    t = true.cpu().numpy().astype(bool)
    if p.sum() == 0 and t.sum() == 0:
        return 0.0
    if p.sum() == 0 or t.sum() == 0:
        return float('inf')
    sds = sd_metrics.compute_surface_distances(t, p, spacing_mm=spacing)
    return float(sd_metrics.compute_robust_hausdorff(sds, 95))

@torch.no_grad()
def evaluate_epoch_mean(
    model,
    val_loader,
    device,
    compute_hd95=False,
    spacing=(1.0,1.0,1.0),
):
    model.eval()
    agg = {k: [] for k in [
        "WT_dice","TC_dice","ET_dice",
        "WT_precision","TC_precision","ET_precision",
        "WT_recall","TC_recall","ET_recall",
        "WT_vol_err","TC_vol_err","ET_vol_err",
    ]}
    if compute_hd95:
        agg.update({k: [] for k in ["WT_hd95","TC_hd95","ET_hd95"]})

    for batch in val_loader:
        # 你自己的 val_loader 可以是 (cases, labels) 或 (cases, labels, meta)
        if len(batch) == 2:
            images, labels = batch
        else:
            images, labels = batch[0], batch[1]

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)  # {0,1,2,3}
        logits = model(images)                         # (B,C,D,H,W)
        pred = torch.argmax(logits, dim=1)             # (B,D,H,W)

        B = pred.size(0)
        for b in range(B):
            pl = pred[b]; tl = labels[b]
            WTp, TCp, ETp = _split_regions(pl)
            WTt, TCt, ETt = _split_regions(tl)

            for name, p, t in [("WT",WTp,WTt),("TC",TCp,TCt),("ET",ETp,ETt)]:
                d  = _dice_bin(p, t)
                pr = _precision_bin(p, t)
                rc = _recall_bin(p, t)
                vp = p.sum().item()
                vt = t.sum().item()
                ve = abs(vp - vt) / (vt + 1e-6) * 100.0  # 绝对百分比体积误差

                agg[f"{name}_dice"].append(d)
                agg[f"{name}_precision"].append(pr)
                agg[f"{name}_recall"].append(rc)
                agg[f"{name}_vol_err"].append(ve)

                if compute_hd95:
                    hd = _hd95_binary(p, t, spacing)
                    if not (math.isnan(hd) or math.isinf(hd)):
                        agg[f"{name}_hd95"].append(hd)

    mean_stats = {k: (sum(v)/len(v) if len(v)>0 else float('nan')) for k, v in agg.items()}
    return mean_stats
