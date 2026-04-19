# 用途：OpenI 胸腔 X 光多標籤分類資料集 + MONAI transforms
# 執行（smoke test）：python dataset.py

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from monai.transforms import (
    Compose,
    EnsureChannelFirst,
    LoadImage,
    RandFlipd,
    RandRotated,
    RandZoomd,
    Resize,
    ScaleIntensity,
    ToTensor,
)
from torch.utils.data import DataLoader, Dataset

LABELS_14 = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
    "Mass", "Nodule", "Pneumonia", "Pneumothorax",
    "Consolidation", "Edema", "Emphysema", "Fibrosis",
    "Pleural Thickening", "Hernia",
]


def build_transforms(image_size: int, split: str) -> Compose:
    """
    MONAI transform pipeline。
    train: flip + rotate + zoom augmentation。
    val/test: resize + normalize only。
    """
    base = [
        LoadImage(image_only=True),          # HWC or HW numpy
        EnsureChannelFirst(),                 # → (C, H, W)
        ScaleIntensity(),                     # [0,1]
        Resize((image_size, image_size)),     # (C, 224, 224)
    ]

    if split == "train":
        aug = [
            RandFlipd(keys=["img"], prob=0.5, spatial_axis=1),
            RandRotated(keys=["img"], prob=0.3, range_x=0.15),
            RandZoomd(keys=["img"], prob=0.3, min_zoom=0.9, max_zoom=1.1),
        ]
        # Note: aug transforms use dict API — handled in __getitem__ directly
        # Here we use non-dict versions for simplicity
        from monai.transforms import RandFlip, RandRotate, RandZoom
        base += [
            RandFlip(prob=0.5, spatial_axis=1),
            RandRotate(prob=0.3, range_x=0.15),
            RandZoom(prob=0.3, min_zoom=0.9, max_zoom=1.1),
        ]

    base.append(ToTensor())
    return Compose(base)


class ChestXrayDataset(Dataset):
    """
    OpenI 多標籤胸腔 X 光資料集。

    Parameters
    ----------
    labels_csv : str | Path
    splits_json : str | Path
    split : str
        "train" | "val" | "test"
    image_size : int
    label_cols : list[str]
        預設使用 LABELS_14
    """

    def __init__(
        self,
        labels_csv: str | Path,
        splits_json: str | Path,
        split: str,
        image_size: int = 224,
        label_cols: list[str] | None = None,
    ):
        self.label_cols = label_cols or LABELS_14
        self.transforms = build_transforms(image_size, split)

        df = pd.read_csv(labels_csv)
        with open(splits_json) as f:
            splits = json.load(f)

        uids = set(splits[split])
        df = df[df["uid"].isin(uids)].reset_index(drop=True)

        # 過濾掉沒有影像路徑的 row
        df = df[df["image_path"].notna() & (df["image_path"] != "")].reset_index(drop=True)

        self.image_paths = df["image_path"].tolist()
        self.labels = df[self.label_cols].values.astype(np.float32)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = self.transforms(self.image_paths[idx])
        lbl = torch.tensor(self.labels[idx], dtype=torch.float32)

        # DenseNet-121 expects 3-channel input
        if img.shape[0] == 1:
            img = img.repeat(3, 1, 1)

        return img, lbl

    @property
    def pos_weight(self) -> torch.Tensor:
        """BCEWithLogitsLoss 的 pos_weight，補償類別不平衡。上限 50 防止梯度爆炸。"""
        pos = self.labels.sum(axis=0)
        neg = len(self.labels) - pos
        weight = neg / np.clip(pos, 1, None)
        weight = np.clip(weight, 1.0, 50.0)
        return torch.tensor(weight, dtype=torch.float32)


def build_dataloaders(cfg: dict) -> dict[str, DataLoader]:
    """config dict → {train, val, test} DataLoader。"""
    loaders = {}
    for split in ("train", "val", "test"):
        ds = ChestXrayDataset(
            labels_csv=cfg["data"]["labels_csv"],
            splits_json=cfg["data"]["splits_json"],
            split=split,
            image_size=cfg["data"]["image_size"],
        )
        loaders[split] = DataLoader(
            ds,
            batch_size=cfg["training"]["batch_size"],
            shuffle=(split == "train"),
            num_workers=cfg["data"]["num_workers"],
            pin_memory=True,
            drop_last=(split == "train"),
        )
    return loaders


# ── Smoke Test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import yaml

    cfg_path = Path(__file__).parent / "config.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    print("Building datasets...")
    loaders = build_dataloaders(cfg)

    for split, loader in loaders.items():
        ds = loader.dataset
        imgs, lbls = next(iter(loader))
        print(f"  {split:5s}  n={len(ds):4d}  batch={imgs.shape}  labels={lbls.shape}"
              f"  pos_rate={lbls.mean():.3f}")
        pw = ds.pos_weight
        print(f"         pos_weight range: [{pw.min():.1f}, {pw.max():.1f}]")

    print("Dataset smoke test passed.")
