# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：把 splits.json 的 train set 平均分成 N 個 FL site
#
# 執行（本機 monai env）：
#   python prepare_fl_splits.py
#   python prepare_fl_splits.py --n_sites 3 --seed 42
#
# 輸出：
#   E:\claude\nvidia-medical-stack\data\openi\processed\fl_splits.json
#
# fl_splits.json 格式：
#   {
#     "site-1": {"train": [...UIDs...], "val": [...UIDs...]},
#     "site-2": {"train": [...], "val": [...]},
#     "site-3": {"train": [...], "val": [...]}
#   }
#
# 規則：
#   - train set 平均分成 n_sites 份，每份互不重疊
#   - val set 全部 site 共用同一份（用於 cross-site 評估一致性）
#   - test set 不動，不進 FL

import argparse
import json
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="把 splits.json 的 train set 平均分配給 N 個 FL site"
    )
    parser.add_argument(
        "--splits_json",
        default=r"E:\claude\nvidia-medical-stack\data\openi\processed\splits.json",
        help="原始 splits.json 路徑",
    )
    parser.add_argument(
        "--output",
        default=r"E:\claude\nvidia-medical-stack\data\openi\processed\fl_splits.json",
        help="輸出 fl_splits.json 路徑",
    )
    parser.add_argument("--n_sites", type=int, default=3, help="FL site 數量")
    parser.add_argument("--seed",    type=int, default=42, help="隨機種子（確保可重現）")
    args = parser.parse_args()

    splits_path = Path(args.splits_json)
    output_path = Path(args.output)

    # 讀取原始 splits
    with open(splits_path, "r") as f:
        splits = json.load(f)

    train_uids = splits.get("train", [])
    val_uids   = splits.get("val",   [])
    test_uids  = splits.get("test",  [])

    print(f"原始 splits: train={len(train_uids)}, val={len(val_uids)}, test={len(test_uids)}")

    # 打亂 train UIDs（固定 seed 確保可重現）
    random.seed(args.seed)
    train_shuffled = train_uids.copy()
    random.shuffle(train_shuffled)

    # 平均切分成 n_sites 份
    n          = len(train_shuffled)
    chunk_size = n // args.n_sites
    remainder  = n % args.n_sites  # 多餘的 sample 平均分給前幾個 site

    fl_splits = {}
    start = 0
    for i in range(args.n_sites):
        site_name = f"site-{i + 1}"
        # 前 remainder 個 site 多分一個 sample
        end = start + chunk_size + (1 if i < remainder else 0)
        site_train = train_shuffled[start:end]
        start = end

        fl_splits[site_name] = {
            "train": site_train,
            "val":   val_uids,  # 全部 site 共用同一份 val set
        }
        print(f"  {site_name}: train={len(site_train)}, val={len(val_uids)}")

    # 驗證：所有 site 的 train UIDs 合集等於原始 train set
    all_site_train = []
    for site_data in fl_splits.values():
        all_site_train.extend(site_data["train"])

    assert set(all_site_train) == set(train_uids), (
        "切分後的 UID 集合與原始 train set 不一致，請檢查"
    )
    assert len(all_site_train) == len(train_uids), (
        "切分後總數不對，有重複或遺漏"
    )
    print(f"✓ 驗證通過：{len(train_uids)} train UIDs 完整分配至 {args.n_sites} 個 site")

    # 儲存
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(fl_splits, f, indent=2, ensure_ascii=False)

    print(f"✓ fl_splits.json 已儲存至：{output_path}")
    print()
    print("下一步：")
    print("  把 fl_splits.json 複製到 container 的 /data/data/openi/processed/fl_splits.json")
    print("  或設定環境變數 FL_SPLITS_JSON 指向對應路徑")


if __name__ == "__main__":
    main()
