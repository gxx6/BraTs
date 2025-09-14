# test_dataset.py
import os, numpy as np, torch
from torch.utils.data import Dataset, DataLoader
from simple3DUnet import simple_uet_model
def _stem(p): return os.path.splitext(os.path.basename(p))[0]
def _is_npz(p): return os.path.splitext(p)[1].lower() == ".npz"

class NPZTestDataset(Dataset):
    """
    读取仅包含图像的 .npz：键 "image" ，形状 (C, H, W, D)
    输出：
      - image: (C, D, H, W) float32
      - id   : 文件名（不含扩展名）
    """
    def __init__(self, img_dir, img_list=None, sort=True):
        self.img_dir = img_dir
        if img_list is None:
            img_list = [f for f in os.listdir(img_dir) if _is_npz(f)]
        if sort:
            img_list = sorted(img_list)
        self.files = img_list
        if len(self.files) == 0:
            raise RuntimeError(f"No .npz found in {img_dir}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        path  = os.path.join(self.img_dir, fname)
        with np.load(path, allow_pickle=False) as data:
            if "image" not in data:
                raise KeyError(f"{path} missing key 'image'")
            x = data["image"]  # (C, H, W, D)
        if x.ndim != 4:
            raise ValueError(f"{path} image must be (C,H,W,D), got {x.shape}")

        # (C,H,W,D) -> (C,D,H,W)
        x = np.transpose(x, (0, 3, 1, 2)).astype(np.float32, copy=False)
        x = torch.from_numpy(x).float()
        return x, _stem(fname)

def make_test_loader(img_dir, img_list=None, batch_size=1, shuffle=False, num_workers=0, pin_memory=False):
    ds = NPZTestDataset(img_dir, img_list=img_list, sort=True)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                        num_workers=num_workers, pin_memory=pin_memory, drop_last=False)
    return loader, ds


@torch.no_grad()
def predict_and_save_on_test(
    model, test_ds, device,
    save_dir="predictions_test",
    batch_size=1, num_workers=0, pin_memory=False,
    use_sliding=False, tile_d=96, overlap=0.5,
    save_probs=False
):
    os.makedirs(save_dir, exist_ok=True)
    model.eval()

    from torch.utils.data import DataLoader
    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=pin_memory, drop_last=False)

    for images, ids in loader:
        # 支持 batch>1，但为了逐例保存，这里按样本循环
        for i in range(images.size(0)):
            x = images[i:i+1].to(device, non_blocking=True)  # (1,C,D,H,W)
            case_id = ids[i]

            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                if use_sliding:
                    logits = _predict_depth_tiled(x, model, tile_d=tile_d, overlap=overlap)  # (1,K,D,H,W)
                else:
                    logits = model(x)  # (1,K,D,H,W)

                probs = torch.softmax(logits, dim=1)   # (1,K,D,H,W)
                pred  = torch.argmax(probs, dim=1)     # (1,D,H,W)

            pred_np = pred.squeeze(0).cpu().numpy().astype(np.uint8)  # (D,H,W)

            if save_probs:
                probs_np = probs.squeeze(0).cpu().numpy().astype(np.float16)  # (K,D,H,W)
                np.savez_compressed(os.path.join(save_dir, f"{case_id}.npz"),
                                    pred=pred_np, prob=probs_np)
            else:
                np.savez_compressed(os.path.join(save_dir, f"{case_id}.npz"),
                                    pred=pred_np)

    print(f"[OK] saved to: {os.path.abspath(save_dir)}")

def _predict_depth_tiled(x, model, tile_d=96, overlap=0.5):
    """仅沿深度 D 维滑窗，避免 OOM；x: (1,C,D,H,W) -> logits: (1,K,D,H,W)"""
    assert x.ndim == 5 and x.size(0) == 1
    _, _, D, H, W = x.shape
    step = max(1, int(tile_d * (1 - overlap)))

    logits_sum = None
    weight_1d  = torch.zeros((D,), device=x.device, dtype=torch.float32)

    for start in range(0, D, step):
        end = min(start + tile_d, D)
        out = model(x[:, :, start:end, :, :])       # (1,K,d,H,W)
        if logits_sum is None:
            K = out.size(1)
            logits_sum = torch.zeros((1, K, D, H, W), device=x.device, dtype=out.dtype)
        logits_sum[:, :, start:end, :, :] += out
        weight_1d[start:end] += 1.0
        if end == D:
            break

    logits_sum /= weight_1d.view(1, 1, D, 1, 1).clamp_min(1.0)
    return logits_sum


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1) 加载模型
    ckpt_path = "logs/best_epoch_weights.pth"
    model = simple_uet_model(in_channels=3, num_classes=4)
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model.to(device).eval()

    # 2) 构建仅图像的测试集 DataLoader / Dataset
    test_img_dir  = "dataset/test/images"     # 改成你的测试集目录
    test_img_list = sorted(os.listdir(test_img_dir))  # 或 None，让函数自动扫描
    test_loader, test_ds = make_test_loader(
        img_dir=test_img_dir,
        img_list=test_img_list,
        batch_size=1,          # 建议 1，逐例保存
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    # 3) 推理并保存预测
    predict_and_save_on_test(
        model=model,
        test_ds=test_ds,
        device=device,
        save_dir="predictions_test",
        batch_size=1,
        num_workers=0,
        pin_memory=False,
        use_sliding=False,     # 显存紧张时改 True
        tile_d=96,
        overlap=0.5,
        save_probs=False       # 需要 softmax 概率就改 True
    )