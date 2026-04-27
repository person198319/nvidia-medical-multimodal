# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：使用 monai.apps.DecathlonDataset 下載 Task03_Liver，並驗證資料完整性
# 執行：python download_dataset.py

import json
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
from monai.apps import DecathlonDataset

# ── 設定 ──────────────────────────────────────────────────
DOWNLOAD_ROOT = Path("D:/claude/nvidia-medical-stack/data/raw")
TASK_NAME     = "Task03_Liver"
DATASET_DIR   = DOWNLOAD_ROOT / TASK_NAME


def download_dataset(root_dir: Path, task: str) -> Path:
    """
    使用 monai.apps.DecathlonDataset 下載指定任務的資料集。

    DecathlonDataset 會自動：
    1. 從官方 Google Drive 下載壓縮檔
    2. 解壓縮至 root_dir / task 目錄
    3. 讀取 dataset.json 建立資料清單

    Parameters
    ----------
    root_dir : Path
        資料集存放的根目錄（Task03_Liver 會建立於此目錄下）
    task : str
        Decathlon 任務名稱，例如 "Task03_Liver"

    Returns
    -------
    Path
        資料集根目錄路徑（root_dir / task）

    Example
    -------
    >>> dataset_dir = download_dataset(Path("data/raw"), "Task03_Liver")
    >>> print(dataset_dir)  # data/raw/Task03_Liver
    """
    root_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Download] Task: {task}")
    print(f"[Download] Target path: {root_dir}")
    print(f"[Download] Using monai.apps.DecathlonDataset (first run will download ~1.9 GB automatically)")
    print("-" * 60)

    # section="training" 下載訓練集；download=True 若已存在則跳過下載
    # cache_rate=0.0：僅下載，不將資料載入 RAM（避免 MemoryError）
    _ = DecathlonDataset(
        root_dir=str(root_dir),
        task=task,
        section="training",
        download=True,
        seed=42,
        val_frac=0.1,
        cache_rate=0.0,
        num_workers=0,
    )

    dataset_path = root_dir / task
    print(f"\n[Download] Complete. Dataset location: {dataset_path}")
    return dataset_path


def verify_folder_structure(dataset_dir: Path) -> bool:
    """
    驗證下載後的資料集目錄結構是否正確。

    Decathlon 標準結構：
    Task03_Liver/
    ├── dataset.json   — 資料集 metadata
    ├── imagesTr/      — 訓練集影像
    ├── labelsTr/      — 訓練集標註
    └── imagesTs/      — 測試集影像（無標註）

    Parameters
    ----------
    dataset_dir : Path
        Task03_Liver 資料集根目錄

    Returns
    -------
    bool
        所有必要目錄與 dataset.json 均存在時回傳 True

    Example
    -------
    >>> ok = verify_folder_structure(Path("data/raw/Task03_Liver"))
    >>> print("結構正確" if ok else "結構異常")
    """
    required = {
        "dataset.json": dataset_dir / "dataset.json",
        "imagesTr/":    dataset_dir / "imagesTr",
        "labelsTr/":    dataset_dir / "labelsTr",
        "imagesTs/":    dataset_dir / "imagesTs",
    }

    print("\n[Verify] Folder structure:")
    all_ok = True
    for name, path in required.items():
        exists = path.exists()
        status = "OK" if exists else "XX MISSING"
        print(f"  [{status}]  {name}")
        if not exists:
            all_ok = False

    return all_ok


def count_cases(dataset_dir: Path) -> dict:
    """
    統計訓練集與測試集的案例數量，並從 dataset.json 讀取 metadata。

    Parameters
    ----------
    dataset_dir : Path
        Task03_Liver 資料集根目錄

    Returns
    -------
    dict
        包含以下鍵：
        - "train_images"  : int  訓練集影像數（imagesTr/）
        - "train_labels"  : int  訓練集標註數（labelsTr/）
        - "test_images"   : int  測試集影像數（imagesTs/）
        - "json_train"    : int  dataset.json 記錄的訓練集數
        - "labels"        : dict 標註類別定義
        - "modality"      : dict 影像模態

    Example
    -------
    >>> stats = count_cases(Path("data/raw/Task03_Liver"))
    >>> print(f"訓練集：{stats['train_images']} 筆")
    """
    # 從 dataset.json 讀取 metadata
    json_path = dataset_dir / "dataset.json"
    with open(json_path, encoding="utf-8") as f:
        meta = json.load(f)

    # 從實際目錄計算檔案數（排除 macOS resource fork 檔 ._xxx）
    images_tr = sorted(p for p in (dataset_dir / "imagesTr").glob("*.nii.gz") if not p.name.startswith("._"))
    labels_tr  = sorted(p for p in (dataset_dir / "labelsTr").glob("*.nii.gz") if not p.name.startswith("._"))
    images_ts  = sorted(p for p in (dataset_dir / "imagesTs").glob("*.nii.gz") if not p.name.startswith("._"))

    stats = {
        "train_images": len(images_tr),
        "train_labels": len(labels_tr),
        "test_images":  len(images_ts),
        "json_train":   meta.get("numTraining", "N/A"),
        "labels":       meta.get("labels", {}),
        "modality":     meta.get("modality", {}),
    }

    print("\n[Stats] Dataset case counts:")
    print(f"  Training images : {stats['train_images']} cases")
    print(f"  Training labels : {stats['train_labels']} cases")
    print(f"  Test images     : {stats['test_images']} cases  (no labels provided officially)")
    print(f"  dataset.json    : {stats['json_train']} training cases recorded")
    print(f"  Modality        : {stats['modality']}")
    print(f"  Label classes   : {stats['labels']}")

    return stats


def inspect_first_case(dataset_dir: Path) -> None:
    """
    讀取第一個訓練案例，顯示基本影像資訊（shape、spacing、像素值範圍）。

    此函式使用 nibabel 直接讀取 NIfTI 檔案，不依賴 MONAI transforms，
    呈現原始影像的未處理狀態供品質確認。

    Parameters
    ----------
    dataset_dir : Path
        Task03_Liver 資料集根目錄

    Returns
    -------
    None
        所有資訊印至 stdout

    Example
    -------
    >>> inspect_first_case(Path("data/raw/Task03_Liver"))
    """
    # 排除 macOS resource fork 檔（._xxx），只保留真實 NIfTI 檔案
    images_tr = sorted(p for p in (dataset_dir / "imagesTr").glob("*.nii.gz") if not p.name.startswith("._"))
    labels_tr  = sorted(p for p in (dataset_dir / "labelsTr").glob("*.nii.gz") if not p.name.startswith("._"))

    if not images_tr:
        print("[Error] No .nii.gz files found in imagesTr")
        return

    img_path = images_tr[0]
    lbl_path = labels_tr[0] if labels_tr else None

    print(f"\n[Preview] First case: {img_path.name}")

    # 使用 nibabel 讀取（不載入全部 voxel，只讀 header）
    img_nib = nib.load(str(img_path))
    img_data = img_nib.get_fdata(dtype=np.float32)

    # 從 affine 矩陣計算 voxel spacing（對角線元素的絕對值）
    affine   = img_nib.affine
    spacing  = np.abs(np.diag(affine)[:3])

    print(f"  Image shape    : {img_data.shape}  (X, Y, Z)")
    print(f"  Voxel spacing  : {spacing[0]:.2f} x {spacing[1]:.2f} x {spacing[2]:.2f}  mm")
    print(f"  Intensity range: [{img_data.min():.1f}, {img_data.max():.1f}]  (Hounsfield Unit)")
    print(f"  Intensity mean : {img_data.mean():.1f}  SD: {img_data.std():.1f}")
    print(f"  Data type      : {img_data.dtype}")

    if lbl_path:
        lbl_nib  = nib.load(str(lbl_path))
        lbl_data = lbl_nib.get_fdata(dtype=np.float32)
        unique_labels = sorted(np.unique(lbl_data).astype(int).tolist())
        liver_voxels  = int((lbl_data == 1).sum())
        tumor_voxels  = int((lbl_data == 2).sum())
        total_voxels  = lbl_data.size

        print(f"\n  Label file     : {lbl_path.name}")
        print(f"  Label shape    : {lbl_data.shape}")
        print(f"  Labels present : {unique_labels}  (0=background, 1=liver, 2=tumor)")
        print(f"  Liver voxels   : {liver_voxels:,}  ({liver_voxels/total_voxels*100:.1f}%)")
        print(f"  Tumor voxels   : {tumor_voxels:,}  ({tumor_voxels/total_voxels*100:.1f}%)")


def main() -> None:
    """
    主流程：下載 Task03_Liver → 驗證目錄結構 → 統計案例數 → 顯示第一筆資訊。
    """
    print("=" * 60)
    print("  Task03_Liver Dataset Download and Verification")
    print("=" * 60)

    # 步驟 1：下載
    dataset_dir = download_dataset(DOWNLOAD_ROOT, TASK_NAME)

    # 步驟 2：驗證目錄結構
    structure_ok = verify_folder_structure(dataset_dir)
    if not structure_ok:
        print("\n[Error] Directory structure is incomplete. Please re-download.")
        sys.exit(1)

    # 步驟 3：統計案例數
    count_cases(dataset_dir)

    # 步驟 4：顯示第一筆影像資訊
    inspect_first_case(dataset_dir)

    print("\n" + "=" * 60)
    print("  Download and verification complete")
    print("=" * 60)


if __name__ == "__main__":
    main()
