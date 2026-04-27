# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：快速評估 Run3 best checkpoint，取得全驗證集 per-class Dice
#       輸出 liver_dice / tumor_dice / mean_dice (26 val cases)

import json
import sys
from pathlib import Path

import torch
from monai.data import CacheDataset, DataLoader, decollate_batch
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric
from monai.networks.nets import SegResNet
from monai.transforms import (
    Activations, AsDiscrete, Compose,
    CropForegroundd, EnsureChannelFirstd, LoadImaged,
    Orientationd, ScaleIntensityRanged, Spacingd, ToTensord,
)

_ROOT      = Path("E:/claude/nvidia-medical-stack")
_CKPT      = _ROOT / "models/checkpoints/ct-seg-run3/best.pth"
_SPLIT_JSON = _ROOT / "data/splits/task03_split_v1.json"

VAL_TRANSFORMS = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    Spacingd(keys=["image", "label"], pixdim=(2.0, 2.0, 2.0),
             mode=("bilinear", "nearest")),
    ScaleIntensityRanged(keys=["image"],
                         a_min=-17, a_max=201,
                         b_min=0.0, b_max=1.0, clip=True),
    CropForegroundd(keys=["image", "label"], source_key="image"),
    ToTensord(keys=["image", "label"]),
])

POST_PRED  = Compose([Activations(softmax=True),
                      AsDiscrete(argmax=True, to_onehot=3)])
POST_LABEL = AsDiscrete(to_onehot=3)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load val list
    with open(_SPLIT_JSON) as f:
        splits = json.load(f)
    val_list = splits.get("val", splits.get("validation", []))
    print(f"Val cases: {len(val_list)}")

    # Dataset
    dataset = CacheDataset(data=val_list, transform=VAL_TRANSFORMS,
                           cache_rate=0.0, num_workers=0)
    loader  = DataLoader(dataset, batch_size=1, num_workers=0)

    # Model
    model = SegResNet(
        spatial_dims=3, in_channels=1, out_channels=3,
        init_filters=32,
        blocks_down=[1, 2, 2, 4],
        blocks_up=[1, 1, 1],
    ).to(device)

    ckpt = torch.load(_CKPT, map_location=device, weights_only=False)
    # Checkpoint format: {"epoch", "model_state", "optim_state", "metrics", "config"}
    state = ckpt.get("model_state", ckpt.get("model_state_dict", ckpt))
    model.load_state_dict(state)
    model.eval()
    print(f"Checkpoint loaded from {_CKPT}")

    dice_metric = DiceMetric(include_background=False, reduction="mean_batch",
                             get_not_nans=False)

    with torch.no_grad():
        for i, batch in enumerate(loader):
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            preds = sliding_window_inference(
                inputs=images, roi_size=(96, 96, 96),
                sw_batch_size=4, predictor=model, overlap=0.25,
            )
            preds_list  = [POST_PRED(p) for p in decollate_batch(preds)]
            labels_list = [POST_LABEL(l) for l in decollate_batch(labels)]
            dice_metric(y_pred=preds_list, y=labels_list)
            if (i + 1) % 5 == 0:
                print(f"  [{i+1}/{len(loader)}] running...")

    per_class = dice_metric.aggregate()
    liver_dice = float(per_class[0])
    tumor_dice = float(per_class[1])
    mean_dice  = float(per_class.mean())

    print("\n" + "=" * 50)
    print("  Run3 Centralized — Full Val Set")
    print("=" * 50)
    print(f"  Liver Dice : {liver_dice:.4f}")
    print(f"  Tumor Dice : {tumor_dice:.4f}")
    print(f"  Mean  Dice : {mean_dice:.4f}")
    print("=" * 50)

    result = {"liver_dice": liver_dice, "tumor_dice": tumor_dice,
              "mean_dice": mean_dice}
    out = _ROOT / "results" / "run3_val_dice.json"
    out.parent.mkdir(exist_ok=True)
    import json as _json
    with open(out, "w") as f:
        _json.dump(result, f, indent=2)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
