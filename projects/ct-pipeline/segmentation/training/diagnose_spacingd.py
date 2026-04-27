# 用途：掃描所有訓練集，找出 MONAI Spacingd(2.0mm) 實際 output size
# 同時測試哪些樣本在 Spacingd 時崩潰
# 執行：python diagnose_spacingd.py

import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

# MONAI transforms
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd
)

SPLITS_FILE = Path("D:/claude/nvidia-medical-stack/data/splits/task03_split_v1.json")
TARGET_PIXDIM = (2.0, 2.0, 2.0)

def test_spacingd(img_path: str) -> dict:
    """
    對單一樣本跑 LoadImaged + EnsureChannelFirstd + Orientationd + Spacingd，
    回傳 output shape 或例外訊息。
    """
    tf = Compose([
        LoadImaged(keys=["image"], image_only=False),
        EnsureChannelFirstd(keys=["image"]),
        Orientationd(keys=["image"], axcodes="RAS"),
        Spacingd(keys=["image"], pixdim=TARGET_PIXDIM, mode="bilinear"),
    ])
    try:
        result = tf({"image": img_path})
        shape = tuple(result["image"].shape[1:])  # (D, H, W) without channel
        voxels = result["image"].shape[1] * result["image"].shape[2] * result["image"].shape[3]
        grid_mb = voxels * 3 * 4 / 1024**2
        return {"ok": True, "shape": shape, "voxels_M": voxels/1e6, "grid_mb": grid_mb}
    except Exception as e:
        return {"ok": False, "error": str(e)}

def main():
    with open(SPLITS_FILE, encoding="utf-8") as f:
        splits = json.load(f)

    all_files = splits["train"] + splits["val"]
    print(f"Testing {len(all_files)} samples (Spacingd 2.0mm)", flush=True)
    print("=" * 60, flush=True)

    results = []
    for i, item in enumerate(all_files):
        name = Path(item["image"]).name
        print(f"[{i+1:3d}/{len(all_files)}] {name} ...", end=" ", flush=True)
        r = test_spacingd(item["image"])
        r["name"] = name
        r["path"] = item["image"]
        results.append(r)
        if r["ok"]:
            print(f"OK  {r['shape']}  {r['voxels_M']:.1f}M  {r['grid_mb']:.0f}MB", flush=True)
        else:
            print(f"FAIL  {r['error'][:80]}", flush=True)

    print("\n=== Summary ===", flush=True)
    ok = [r for r in results if r["ok"]]
    fail = [r for r in results if not r["ok"]]
    print(f"Success: {len(ok)}  Failed: {len(fail)}", flush=True)

    if ok:
        grid_mbs = [r["grid_mb"] for r in ok]
        ok_sorted = sorted(ok, key=lambda x: x["grid_mb"], reverse=True)
        print(f"Max grid MB: {max(grid_mbs):.0f}  Median: {np.median(grid_mbs):.0f}", flush=True)
        print("\nTop 10 largest:", flush=True)
        for r in ok_sorted[:10]:
            print(f"  {r['name']}  {r['shape']}  {r['grid_mb']:.0f}MB", flush=True)

    if fail:
        print("\nFailed list:", flush=True)
        for r in fail:
            print(f"  {r['name']}  {r['error'][:100]}", flush=True)

if __name__ == "__main__":
    main()
