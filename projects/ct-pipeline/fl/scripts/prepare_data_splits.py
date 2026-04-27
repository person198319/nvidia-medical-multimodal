# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：將 Task03_Liver 切分成 3 個 FL site 的 train/val 清單
#
# 執行範例：
#   python scripts/prepare_data_splits.py
#   python scripts/prepare_data_splits.py --data-root D:/claude/nvidia-medical-stack/data/raw/Task03_Liver

import argparse
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

# Allow importing data_utils from the job custom directory
sys.path.insert(0, str(Path(__file__).parent.parent / "jobs" / "ct_seg_fedavg" / "app" / "custom"))
from data_utils import create_site_splits


def main():
    parser = argparse.ArgumentParser(
        description="Partition Task03_Liver into FL site splits",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="D:/claude/nvidia-medical-stack/data/raw/Task03_Liver",
        help="Task03_Liver root directory (must contain imagesTr/ and labelsTr/)",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="D:/claude/nvidia-medical-stack/data/splits/fl_splits.json",
        help="Output path for the FL site splits JSON",
    )
    parser.add_argument(
        "--n-sites",
        type=int,
        default=3,
        help="Number of simulated hospital sites",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Fraction of each site's data reserved for validation",
    )
    args = parser.parse_args()

    logging.info("Preparing FL data splits")
    logging.info(f"  Data root  : {args.data_root}")
    logging.info(f"  Output     : {args.output_json}")
    logging.info(f"  Sites      : {args.n_sites}")
    logging.info(f"  Val ratio  : {args.val_ratio}")

    create_site_splits(
        data_root=args.data_root,
        output_json=args.output_json,
        n_sites=args.n_sites,
        val_ratio=args.val_ratio,
    )
    logging.info("Done. Copy the output JSON to each site's /data/splits.json.")


if __name__ == "__main__":
    main()
