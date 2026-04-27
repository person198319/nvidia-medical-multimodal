# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：OpenI 胸腔 X 光多標籤分類資料集（Phase 7-b，ViT 單通道版）
# 資料來源：data/openi/processed/（由 chest-xray-report Phase 1 產出，直接沿用）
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
    RandAdjustContrast,
    RandFlip,
    RandGaussianNoise,
    RandRotate,
    RandZoom,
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
    MONAI transform pipeline。ViT 版本：單通道，訓練時加強 augmentation。

    Parameters
    ----------
    image_size : int
        目標影像大小（正方形）
    split : str
        "train" | "val" | "test"

    Returns
    -------
    Compose
    """
    base = [
        LoadImage(image_only=True),
        EnsureChannelFirst(),                  # → (1, H, W) 單通道
        ScaleIntensity(),                      # 像素值歸一化至 [0, 1]
        Resize((image_size, image_size)),
    ]

    if split == "train":
        # ViT 資料量小，用較強的 augmentation 補償
        base += [
            RandFlip(prob=0.5, spatial_axis=1),
            RandRotate(prob=0.4, range_x=0.2),
            RandZoom(prob=0.3, min_zoom=0.85, max_zoom=1.15),
            RandAdjustContrast(prob=0.3, gamma=(0.8, 1.2)),
            RandGaussianNoise(prob=0.2, std=0.02),
        ]

    base.append(ToTensor())
    return Compose(base)


class ChestXrayDataset(Dataset):
    """
    OpenI 多標籤胸腔 X 光資料集（ViT 版，單通道輸出）。

    Parameters
    ----------
    labels_csv : str | Path
        processed/labels.csv 路徑
    splits_json : str | Path
        processed/splits.json 路徑
    split : str
        "train" | "val" | "test"
    image_size : int
        影像縮放大小，預設 224
    label_cols : list[str] | None
        標籤欄位名稱，預設 LABELS_14

    Examples
    --------
    >>> ds = ChestXrayDataset("labels.csv", "splits.json", "train")
    >>> img, lbl = ds[0]
    >>> img.shape  # (1, 224, 224)
    """

    def __init__(
        self,
        labels_csv: str | Path,
        splits_json: str | Path,
        split: str,
        image_size: int = 224,
        label_cols: list[str] | None = None,
        win_prefix: str | None = None,
        mnt_prefix: str | None = None,
    ):
        self.label_cols = label_cols or LABELS_14
        self.transforms = build_transforms(image_size, split)

        df = pd.read_csv(labels_csv)
        with open(splits_json) as f:
            splits = json.load(f)

        uids = set(splits[split])
        df = df[df["uid"].isin(uids)].reset_index(drop=True)
        df = df[df["image_path"].notna() & (df["image_path"] != "")].reset_index(drop=True)

        # labels.csv 的 image_path 是 Windows 路徑，容器內需替換前綴
        if win_prefix and mnt_prefix:
            df["image_path"] = df["image_path"].str.replace(
                win_prefix, mnt_prefix, regex=False
            ).str.replace("\\", "/", regex=False)

        self.image_paths = df["image_path"].tolist()
        self.labels = df[self.label_cols].values.astype(np.float32)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = self.transforms(self.image_paths[idx])   # (1, H, W)
        lbl = torch.tensor(self.labels[idx], dtype=torch.float32)
        return img, lbl

    @property
    def pos_weight(self) -> torch.Tensor:
        """
        BCEWithLogitsLoss 的 pos_weight，補償類別不平衡。

        Returns
        -------
        Tensor (14,)
        """
        pos = self.labels.sum(axis=0)
        neg = len(self.labels) - pos
        weight = neg / np.clip(pos, 1, None)
        return torch.tensor(np.clip(weight, 1.0, 50.0), dtype=torch.float32)


def build_dataloaders(cfg: dict) -> dict[str, DataLoader]:
    """
    從 config dict 建立 train/val/test DataLoader。

    Parameters
    ----------
    cfg : dict
        config.yaml 完整內容

    Returns
    -------
    dict[str, DataLoader]
    """
    loaders = {}
    for split in ("train", "val", "test"):
        ds = ChestXrayDataset(
            labels_csv=cfg["data"]["labels_csv"],
            splits_json=cfg["data"]["splits_json"],
            split=split,
            image_size=cfg["data"]["image_size"],
            win_prefix=cfg["data"].get("win_prefix"),
            mnt_prefix=cfg["data"].get("mnt_prefix"),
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

    print("Dataset smoke test passed.")
