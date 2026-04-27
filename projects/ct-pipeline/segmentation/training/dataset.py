# 用途：建立 Task03_Liver 的資料分割、CacheDataset 與 DataLoader
# 執行（smoke test）：python dataset.py

import json
import random
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import psutil
import yaml
from monai.data import CacheDataset, DataLoader, list_data_collate

# 同目錄下的 transforms 模組
sys.path.insert(0, str(Path(__file__).parent))
from transforms import get_train_transforms, get_val_transforms

# ── 路徑常數 ──────────────────────────────────────────────
DATASET_DIR  = Path("E:/claude/nvidia-medical-stack/data/raw/Task03_Liver")
SPLITS_DIR   = Path("E:/claude/nvidia-medical-stack/data/splits")
SPLITS_FILE  = SPLITS_DIR / "task03_split_v1.json"
CONFIG_FILE  = Path(__file__).parent / "config.yaml"


def load_config(config_path: Path = CONFIG_FILE) -> dict:
    """
    讀取 YAML 訓練設定檔。

    Parameters
    ----------
    config_path : Path
        config.yaml 路徑

    Returns
    -------
    dict
        完整設定字典

    Example
    -------
    >>> config = load_config()
    >>> print(config["training"]["batch_size"])
    """
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def create_splits(
    dataset_dir: Path = DATASET_DIR,
    output_path: Path = SPLITS_FILE,
    val_frac: float = 0.2,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """
    讀取 dataset.json，切分 train/val，並將結果存成 JSON 檔案。

    切分比例：train 80% / val 20%（對 131 筆 → train 104、val 27）
    路徑轉換：dataset.json 的相對路徑轉為絕對路徑，方便跨目錄執行。

    Parameters
    ----------
    dataset_dir : Path
        Task03_Liver 資料集根目錄
    output_path : Path
        切分結果 JSON 的儲存路徑
    val_frac : float
        驗證集比例，預設 0.2
    seed : int
        隨機種子，確保切分可重現

    Returns
    -------
    tuple[list[dict], list[dict]]
        (train_files, val_files)
        每個元素為 {"image": 絕對路徑, "label": 絕對路徑}

    Example
    -------
    >>> train_files, val_files = create_splits()
    >>> print(f"train: {len(train_files)}, val: {len(val_files)}")
    """
    # 讀取 dataset.json
    with open(dataset_dir / "dataset.json", encoding="utf-8") as f:
        meta = json.load(f)

    # 將相對路徑轉為絕對路徑，並排除 macOS resource fork 檔
    all_files = []
    for item in meta["training"]:
        # dataset.json 的路徑格式：./imagesTr/liver_0.nii.gz
        img_rel = item["image"].lstrip("./")
        lbl_rel = item["label"].lstrip("./")
        img_path = dataset_dir / img_rel
        lbl_path = dataset_dir / lbl_rel

        # 排除 macOS resource fork 檔（._xxx）
        if img_path.name.startswith("._") or not img_path.exists():
            continue

        all_files.append({
            "image": str(img_path),
            "label": str(lbl_path),
        })

    # 固定種子洗牌後切分
    random.seed(seed)
    random.shuffle(all_files)

    n_val = int(len(all_files) * val_frac)
    val_files   = all_files[:n_val]
    train_files = all_files[n_val:]

    # 儲存切分結果
    output_path.parent.mkdir(parents=True, exist_ok=True)
    splits = {
        "seed":       seed,
        "val_frac":   val_frac,
        "n_train":    len(train_files),
        "n_val":      len(val_files),
        "train":      train_files,
        "val":        val_files,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2, ensure_ascii=False)

    print(f"[Split] train: {len(train_files)} cases / val: {len(val_files)} cases")
    print(f"[Split] Saved to: {output_path}")
    return train_files, val_files


def load_splits(splits_path: Path = SPLITS_FILE) -> tuple[list[dict], list[dict]]:
    """
    讀取已存在的資料分割 JSON，避免重複切分。

    Parameters
    ----------
    splits_path : Path
        task03_split_v1.json 路徑

    Returns
    -------
    tuple[list[dict], list[dict]]
        (train_files, val_files)

    Example
    -------
    >>> train_files, val_files = load_splits()
    """
    with open(splits_path, encoding="utf-8") as f:
        splits = json.load(f)
    return splits["train"], splits["val"]


class SafeCacheDataset(CacheDataset):
    """
    CacheDataset 加強版：單筆載入失敗時印出錯誤並跳過，不中止整體快取。
    每 10 筆顯示一次進度與當前 RAM 使用量。
    """

    def _fill_cache(self, indices=None) -> list:
        """
        覆寫快取填充方法：逐筆處理，加入錯誤處理與進度顯示。

        Returns
        -------
        list
            長度 = len(self.data)；載入失敗的項目為 None（訓練時重新載入）
        """
        if indices is None:
            indices = list(range(len(self.data)))
        if not indices:
            return []

        # result 長度需與 indices 一致（MONAI CacheDataset 以 indices 長度為快取大小）
        result = []
        failed = 0

        print(f"  Starting cache for {len(indices)} items...")
        for i, idx in enumerate(indices):
            img_name = Path(self.data[idx].get("image", "unknown")).name
            try:
                result.append(self._load_cache_item(idx))
            except Exception as e:
                failed += 1
                result.append(None)
                print(f"\n  [Skip] {img_name}  ({type(e).__name__}: {e})")

            completed = i + 1
            # 每 10 筆顯示進度與 RAM
            if completed % 10 == 0 or completed == len(indices):
                ram = psutil.virtual_memory()
                valid = completed - failed
                print(
                    f"  Progress: {completed:3d}/{len(indices)}  "
                    f"Valid: {valid}  "
                    f"RAM: {ram.used/1024**3:.1f}/{ram.total/1024**3:.1f} GB "
                    f"({ram.percent:.0f}%)",
                    flush=True,
                )

        if failed:
            print(f"\n  [WARNING] {failed} item(s) failed to load (skipped; will retry during training)")
        return result


def filter_oversized_volumes(
    data_files: list[dict],
    target_pixdim: tuple = (2.0, 2.0, 2.0),
    max_voxels: int = 25_000_000,
) -> tuple[list[dict], list[dict]]:
    """
    讀取 NIfTI header（不載入影像本體），預估重取樣後的 voxel 數，
    過濾掉超過門檻的超大體積，防止 Spacingd 的 affine_grid 分配
    過大連續記憶體塊導致 OOM / access violation。

    技術背景：
    MONAI Spacingd 使用 torch.nn.functional.affine_grid，需預先分配
    一個 shape=(N, D, H, W, 3) 的座標格張量。以 float32 計算，
    25M voxels × 3 × 4 bytes ≈ 300 MB；在 Windows 記憶體碎片化的
    環境下，更保守的門檻可避免訓練後期 RAM 累積導致的 access violation。

    Parameters
    ----------
    data_files : list[dict]
        資料清單，每筆含 "image" 鍵（絕對路徑）
    target_pixdim : tuple
        Spacingd 的目標體素大小（mm），需與 transforms.py 一致
    max_voxels : int
        重取樣後 voxel 數上限，預設 25M（≈ 300 MB affine_grid）

    Returns
    -------
    tuple[list[dict], list[dict]]
        (kept_files, removed_files)

    Example
    -------
    >>> kept, removed = filter_oversized_volumes(train_files)
    >>> print(f"保留 {len(kept)}, 過濾 {len(removed)}")
    """
    kept: list[dict] = []
    removed: list[dict] = []

    for item in data_files:
        try:
            img_nib = nib.load(item["image"])
            shape = img_nib.shape[:3]          # (X, Y, Z)
            zooms = img_nib.header.get_zooms()[:3]  # (dx, dy, dz) mm

            # 估算重取樣後的體積大小
            out_voxels = 1
            for s, z, t in zip(shape, zooms, target_pixdim):
                out_voxels *= max(1, round(s * float(z) / float(t)))

            if out_voxels > max_voxels:
                grid_mb = out_voxels * 3 * 4 / 1024**2
                print(
                    f"  [過濾] {Path(item['image']).name}  "
                    f"原始={shape}  spacing={tuple(round(float(z),2) for z in zooms)}  "
                    f"估算重取樣後={out_voxels/1e6:.1f}M voxels "
                    f"(affine_grid≈{grid_mb:.0f}MB > 限制)"
                )
                removed.append(item)
            else:
                kept.append(item)
        except Exception as e:
            # header 讀取失敗時保留（交由訓練時的 OOM catch 處理）
            kept.append(item)

    return kept, removed


def build_dataset(
    data_files: list[dict],
    transforms,
    cache_rate: float = 1.0,
    num_workers: int = 4,
) -> CacheDataset:
    """
    建立 MONAI CacheDataset。

    CacheDataset 在第一次建立時，將所有資料的「確定性前處理」
    （LoadImaged → CropForegroundd 等隨機 transform 之前的步驟）
    快取至 RAM，後續 epoch 直接從快取讀取，大幅加速訓練。

    Parameters
    ----------
    data_files : list[dict]
        資料清單，每筆含 "image" 與 "label" 鍵（絕對路徑）
    transforms : Compose
        MONAI Transform Pipeline
    cache_rate : float
        快取比例，1.0 = 全快取（需約 8-12 GB RAM）
        記憶體不足請降至 0.5 或使用 SmartCacheDataset
    num_workers : int
        快取建立時的平行執行緒數
        Windows 下建議設 0（避免多程序 fork 問題）

    Returns
    -------
    CacheDataset

    Example
    -------
    >>> ds = build_dataset(train_files, get_train_transforms(), cache_rate=0.0)
    >>> print(f"dataset size: {len(ds)}")
    """
    return SafeCacheDataset(
        data=data_files,
        transform=transforms,
        cache_rate=cache_rate,
        num_workers=0,      # 單執行緒，確保 SafeCacheDataset 的進度/錯誤顯示正確
    )


def build_dataloader(
    dataset: CacheDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool = True,
    persistent_workers: bool = False,
) -> DataLoader:
    """
    建立 MONAI DataLoader。

    使用 list_data_collate 處理 train_transforms 中
    RandCropByPosNegLabeld 回傳 list 的情況。
    若 batch_size=2, num_samples=4，每批次實際包含 8 個 patch。

    Parameters
    ----------
    dataset : CacheDataset
        MONAI Dataset 物件
    batch_size : int
        批次大小（影像數，不是 patch 數）
    shuffle : bool
        訓練集 True，驗證/測試集 False
    num_workers : int
        DataLoader 讀取執行緒數
        Windows spawn 模式：需在 if __name__ == '__main__' 內使用
    pin_memory : bool
        鎖定記憶體，加速 CPU→GPU 傳輸
    persistent_workers : bool
        True 時 worker process 在 epoch 結束後保持存活，避免每 epoch 重新 spawn；
        num_workers=0 時必須設 False（否則 PyTorch 報錯）

    Returns
    -------
    DataLoader

    Example
    -------
    >>> loader = build_dataloader(train_ds, batch_size=2, shuffle=True, num_workers=4, persistent_workers=True)
    >>> batch = next(iter(loader))
    >>> print(batch["image"].shape)  # (8, 1, 96, 96, 96)
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=list_data_collate,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )


def get_dataloaders(
    config: dict,
    cache_rate_override: float = None,
    num_workers_override: int = None,
) -> tuple[DataLoader, DataLoader, tuple[list, list]]:
    """
    一次性建立 train / val 兩個 DataLoader。

    若 splits JSON 已存在則直接讀取，否則重新切分並儲存。

    Parameters
    ----------
    config : dict
        從 config.yaml 讀入的完整設定字典
    cache_rate_override : float, optional
        覆蓋 config 中的 cache_rate（用於 smoke test 省記憶體）
    num_workers_override : int, optional
        覆蓋 config 中的 num_workers（Windows 建議設 0）

    Returns
    -------
    tuple[DataLoader, DataLoader, tuple[list, list]]
        (train_loader, val_loader, (train_files, val_files))

    Example
    -------
    >>> config = load_config()
    >>> train_loader, val_loader, _ = get_dataloaders(config, cache_rate_override=0.0)
    """
    cfg_dl  = config["dataloader"]
    cfg_tr  = config["training"]
    cfg_tf  = config["transforms"]

    cache_rate  = cache_rate_override  if cache_rate_override  is not None else cfg_dl["cache_rate"]
    num_workers = num_workers_override if num_workers_override is not None else cfg_dl["num_workers"]
    # persistent_workers 需 num_workers > 0；num_workers=0 時強制設 False
    persistent_workers = cfg_dl.get("persistent_workers", False) and (num_workers > 0)

    # 取得資料分割
    if SPLITS_FILE.exists():
        print(f"[Data] Loading existing split: {SPLITS_FILE}")
        train_files, val_files = load_splits(SPLITS_FILE)
    else:
        print("[Data] Split file not found; creating new split...")
        train_files, val_files = create_splits(seed=cfg_tr["seed"])

    # 過濾超大體積（防止 Spacingd affine_grid OOM / access violation）
    target_pixdim = tuple(cfg_tf.get("pixdim", [2.0, 2.0, 2.0]))
    print(f"[Filter] Scanning NIfTI headers; filtering volumes with affine_grid > 300 MB (target={target_pixdim})...")
    train_files, train_removed = filter_oversized_volumes(train_files, target_pixdim=target_pixdim)
    val_files,   val_removed   = filter_oversized_volumes(val_files,   target_pixdim=target_pixdim)
    total_removed = len(train_removed) + len(val_removed)
    print(f"[Filter] Done: kept train={len(train_files)}, val={len(val_files)}; removed {total_removed} case(s)")

    # 建立 Transform Pipeline
    train_tf = get_train_transforms(
        roi_size=cfg_tf["roi_size"],
        num_samples=cfg_tf["num_samples"],
        pos=cfg_tf["pos_sample_ratio"],
        neg=cfg_tf["neg_sample_ratio"],
    )
    val_tf = get_val_transforms()

    # 建立 Dataset
    print(f"[Data] Building CacheDataset (cache_rate={cache_rate})...")
    train_ds = build_dataset(train_files, train_tf, cache_rate, num_workers)
    val_ds   = build_dataset(val_files,   val_tf,   cache_rate, num_workers)

    # 建立 DataLoader
    train_loader = build_dataloader(
        train_ds,
        batch_size=cfg_tr["batch_size"],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=cfg_dl["pin_memory"],
        persistent_workers=persistent_workers,
    )
    val_loader = build_dataloader(
        val_ds,
        batch_size=1,       # 驗證時一次一個完整體積
        shuffle=False,
        num_workers=num_workers,
        pin_memory=cfg_dl["pin_memory"],
        persistent_workers=persistent_workers,
    )

    return train_loader, val_loader, (train_files, val_files)


# ══════════════════════════════════════════════════════════
# Smoke Test
# ══════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 55)
    print("  Dataset / DataLoader Smoke Test")
    print("=" * 55)

    config = load_config()

    # 先確認資料分割
    if not SPLITS_FILE.exists():
        train_files, val_files = create_splits(seed=config["training"]["seed"])
    else:
        train_files, val_files = load_splits(SPLITS_FILE)

    print(f"\n[Split] train: {len(train_files)} cases / val: {len(val_files)} cases")

    # cache_rate=0.0、num_workers=0：快速測試不佔 RAM
    print("\n[DataLoader] Building (cache_rate=0.0, no caching)...")
    train_loader, val_loader, _ = get_dataloaders(
        config,
        cache_rate_override=0.0,
        num_workers_override=0,
    )

    # 取一個 train batch
    print("\n[Train] Fetching first batch...")
    train_batch = next(iter(train_loader))
    train_img = train_batch["image"]
    train_lbl = train_batch["label"]
    print(f"  image shape : {tuple(train_img.shape)}  "
          f"(batch_size x num_samples, C, D, H, W)")
    print(f"  label shape : {tuple(train_lbl.shape)}")
    print(f"  image range : [{train_img.min():.3f}, {train_img.max():.3f}]")
    print(f"  label unique: {train_lbl.unique().tolist()}")

    # 取一個 val batch（全體積，不裁 patch）
    print("\n[Val] Fetching first batch (full volume)...")
    val_batch = next(iter(val_loader))
    val_img = val_batch["image"]
    val_lbl = val_batch["label"]
    print(f"  image shape : {tuple(val_img.shape)}")
    print(f"  label shape : {tuple(val_lbl.shape)}")

    print("\n[Result] Dataset smoke test passed")
    print("=" * 55)
