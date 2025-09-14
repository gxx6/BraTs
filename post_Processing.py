import os, numpy as np, csv
import nibabel as nib

def sanity_scan_npz_dir(npz_dir, num_classes=4, out_csv="pred_summary.csv"):
    rows = []
    for f in sorted(os.listdir(npz_dir)):
        if not f.endswith(".npz"): continue
        path = os.path.join(npz_dir, f)
        data = np.load(path)
        pred = data["pred"]  # (D,H,W)
        uniq = np.unique(pred)
        bad = [v for v in uniq if (v<0 or v>=num_classes)]
        counts = [int((pred==k).sum()) for k in range(num_classes)]
        rows.append([f, pred.shape, ";".join(map(str,uniq)), ";".join(map(str,counts)), "OK" if not bad else f"BAD:{bad}"])
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["file","shape(D,H,W)","labels","counts_per_class","status"])
        w.writerows(rows)
    print(f"[OK] wrote {out_csv}")


def npz_to_nii_simple(npz_dir, out_dir, spacing=(1.0,1.0,1.0)):
    os.makedirs(out_dir, exist_ok=True)
    aff = np.diag([spacing[0], spacing[1], spacing[2], 1.0]).astype(np.float32)
    for f in sorted(os.listdir(npz_dir)):
        if not f.endswith(".npz"): continue
        pred = np.load(os.path.join(npz_dir,f))["pred"]  # (D,H,W)
        arr_hwd = np.transpose(pred, (1,2,0))            # (H,W,D)
        nib.save(nib.Nifti1Image(arr_hwd.astype(np.uint8), aff),
                 os.path.join(out_dir, f.replace(".npz", ".nii.gz")))
    print(f"[OK] wrote NIfTI to {out_dir}")


if __name__ == '__main__':
    sanity_scan_npz_dir("predictions_test", num_classes=4, out_csv="pred_summary.csv") # 批量体检，看看有没有哪个病例是异常的，最后
    npz_to_nii_simple("predictions_test", "predictions_test_nii", spacing=(1.0, 1.0, 1.0)) #将预测结果npz文件转换会 NIfTI文件
