# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：FL 資料分割工具
#       將 Task03_Liver 資料集均分成 3 個 site，模擬多醫院場景
#       每個 site 有自己的 train/val 清單，彼此不共享原始影像

import json
import logging
import math
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def load_site_datalist(
    splits_json: str,
    site_name: str,
) -> tuple[list[dict], list[dict]]:
    """
    Load train/val file lists for a specific FL site.

    The splits JSON is expected to have structure:
    {
      "site-1": {"train": [...], "val": [...]},
      "site-2": {"train": [...], "val": [...]},
      "site-3": {"train": [...], "val": [...]}
    }

    Parameters
    ----------
    splits_json : str
        Path to the site splits JSON file
    site_name : str
        Site identifier, e.g. "site-1", "site-2", "site-3"

    Returns
    -------
    tuple[list[dict], list[dict]]
        (train_list, val_list) — each item has "image" and "label" keys

    Example
    -------
    >>> train, val = load_site_datalist("/data/splits/fl_splits_linux.json", "site-1")
    >>> print(len(train), len(val))   # ~35, ~9
    """
    path = Path(splits_json)
    if not path.exists():
        raise FileNotFoundError(
            f"Splits file not found: {splits_json}\n"
            f"Expected at pod mount: /data/splits/fl_splits_linux.json"
        )
    with open(path) as f:
        all_splits = json.load(f)

    if site_name not in all_splits:
        available = list(all_splits.keys())
        raise KeyError(f"Site '{site_name}' not in splits. Available: {available}")

    site_data = all_splits[site_name]
    train_list = site_data["train"]
    val_list   = site_data["val"]

    logger.info(
        f"[{site_name}] Loaded {len(train_list)} train, {len(val_list)} val cases"
    )
    return train_list, val_list


def create_site_splits(
    data_root: str,
    output_json: str,
    n_sites: int = 3,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> None:
    """
    Partition Task03_Liver dataset into N equal sites and save as JSON.

    Data is shuffled with fixed seed, then split into N chunks.
    Each chunk is further split into train/val by val_ratio.

    Parameters
    ----------
    data_root : str
        Root directory, expects imagesTr/ and labelsTr/ subdirectories
    output_json : str
        Output path for the site splits JSON
    n_sites : int
        Number of simulated hospital sites (default 3)
    val_ratio : float
        Fraction of each site's data used for validation (default 0.2)
    seed : int
        Random seed for reproducibility

    Example
    -------
    >>> create_site_splits(
    ...     data_root="/data/raw/Task03_Liver",
    ...     output_json="/data/splits/fl_splits_linux.json",
    ... )
    """
    import random
    random.seed(seed)

    root = Path(data_root)
    images_dir = root / "imagesTr"
    labels_dir = root / "labelsTr"

    if not images_dir.exists():
        raise FileNotFoundError(f"imagesTr not found under {data_root}")

    # Exclude macOS AppleDouble resource fork files (._filename)
    image_files = sorted(
        f for f in images_dir.glob("*.nii.gz") if not f.name.startswith("._")
    )
    if not image_files:
        raise FileNotFoundError(f"No .nii.gz files found in {images_dir}")

    # Build paired list
    pairs = []
    for img_path in image_files:
        lbl_path = labels_dir / img_path.name
        if lbl_path.exists():
            pairs.append({"image": str(img_path), "label": str(lbl_path)})

    random.shuffle(pairs)
    total = len(pairs)
    logger.info(f"Total cases: {total}, splitting into {n_sites} sites")

    # Divide into N sites
    site_size = math.ceil(total / n_sites)
    all_splits = {}

    for i in range(n_sites):
        site_name  = f"site-{i + 1}"
        start      = i * site_size
        end        = min(start + site_size, total)
        site_pairs = pairs[start:end]

        n_val      = max(1, int(len(site_pairs) * val_ratio))
        val_list   = site_pairs[:n_val]
        train_list = site_pairs[n_val:]

        all_splits[site_name] = {"train": train_list, "val": val_list}
        logger.info(
            f"  {site_name}: {len(train_list)} train + {len(val_list)} val "
            f"({len(site_pairs)} total)"
        )

    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_splits, f, indent=2)

    logger.info(f"Splits saved to {output_json}")
