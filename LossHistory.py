# history_epoch.py
import os, csv
class LossHistoryEpoch:
    def __init__(self, save_dir, tb_writer=None):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.csv_epoch = os.path.join(save_dir, "train_epoch_log.csv")
        self.tb = tb_writer
        if not os.path.exists(self.csv_epoch):
            with open(self.csv_epoch, 'w', newline='') as f:
                csv.writer(f).writerow([
                    "epoch","train_loss","val_loss",
                    "WT_dice","TC_dice","ET_dice",
                    "WT_precision","TC_precision","ET_precision",
                    "WT_recall","TC_recall","ET_recall",
                    "WT_vol_err","TC_vol_err","ET_vol_err",
                    "WT_hd95","TC_hd95","ET_hd95",
                    "lr","grad_norm","amp_scale","is_best"
                ])

    def log_epoch(self, epoch, train_loss, val_loss, stats, lr,
                  grad_norm=None, amp_scale=None, is_best=False):
        row = [
            epoch, train_loss, val_loss,
            stats.get("WT_dice", float('nan')),
            stats.get("TC_dice", float('nan')),
            stats.get("ET_dice", float('nan')),
            stats.get("WT_precision", float('nan')),
            stats.get("TC_precision", float('nan')),
            stats.get("ET_precision", float('nan')),
            stats.get("WT_recall", float('nan')),
            stats.get("TC_recall", float('nan')),
            stats.get("ET_recall", float('nan')),
            stats.get("WT_vol_err", float('nan')),
            stats.get("TC_vol_err", float('nan')),
            stats.get("ET_vol_err", float('nan')),
            stats.get("WT_hd95", float('nan')),
            stats.get("TC_hd95", float('nan')),
            stats.get("ET_hd95", float('nan')),
            lr,
            grad_norm if grad_norm is not None else "",
            amp_scale if amp_scale is not None else "",
            int(is_best),
        ]
        with open(self.csv_epoch, 'a', newline='') as f:
            csv.writer(f).writerow(row)

        if self.tb is not None:
            step = epoch
            # Loss
            self.tb.add_scalar("Loss/train", train_loss, step)
            self.tb.add_scalar("Loss/val",   val_loss,   step)
            # Dice
            for r in ["WT","TC","ET"]:
                if f"{r}_dice" in stats:
                    self.tb.add_scalar(f"Dice_val/{r}", stats[f"{r}_dice"], step)
            # Precision/Recall
            for r in ["WT","TC","ET"]:
                for m in ["precision","recall"]:
                    key = f"{r}_{m}"
                    if key in stats:
                        self.tb.add_scalar(f"{m.capitalize()}_val/{r}", stats[key], step)
            # HD95（可选）
            for r in ["WT","TC","ET"]:
                key = f"{r}_hd95"
                if key in stats:
                    self.tb.add_scalar(f"HD95_val/{r}", stats[key], step)
            # 优化相关
            self.tb.add_scalar("LR", lr, step)
            if grad_norm is not None:
                self.tb.add_scalar("GradNorm", grad_norm, step)
            if amp_scale is not None:
                self.tb.add_scalar("AMP/scale", amp_scale, step)
