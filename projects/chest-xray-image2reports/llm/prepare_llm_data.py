# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：Phase 7-b LLM 訓練資料準備
#       凍結 ViT → 推論所有影像 → 生成結構化 prompt → 配對 OpenI 報告 → 輸出 JSONL
#
# 前置條件：
#   - ViT 訓練完成，checkpoint 在 /workspace/models/checkpoints/chest-xray-vit/best.pt
#   - (建議) TRT FP16 engine 已匯出（Step 2 完成後），可切換 USE_TRT=True
#
# 執行：python prepare_llm_data.py
#        python prepare_llm_data.py --use-trt

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

# vit_classifier 路徑（同一專案下）
VIT_DIR = Path(__file__).parent.parent / "vit_classifier"
sys.path.insert(0, str(VIT_DIR))
from dataset import ChestXrayDataset  # noqa: E402
from model import build_model          # noqa: E402

# ── 路徑設定（容器內） ────────────────────────────────────────────────────────
WORKSPACE = Path("/workspace")
LABELS_CSV    = WORKSPACE / "data/openi/processed/labels.csv"
SPLITS_JSON   = WORKSPACE / "data/openi/processed/splits.json"
REPORTS_JSONL = WORKSPACE / "data/openi/processed/cleaned_reports.jsonl"
VIT_CKPT      = WORKSPACE / "models/checkpoints/chest-xray-vit/best.pt"
VIT_CONFIG    = VIT_DIR / "config.yaml"
OUTPUT_DIR    = WORKSPACE / "data/openi/processed/phase7b"

WIN_PREFIX = "E:\\claude\\nvidia-medical-stack"
MNT_PREFIX = "/workspace"

# ── 標籤定義 ─────────────────────────────────────────────────────────────────
LABELS_14 = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
    "Mass", "Nodule", "Pneumonia", "Pneumothorax",
    "Consolidation", "Edema", "Emphysema", "Fibrosis",
    "Pleural Thickening", "Hernia",
]

HIGH_THRESH = 0.50
MOD_THRESH  = 0.20

# ── 解剖區域映射（14×14 patches，PA 胸腔 X 光）───────────────────────────────
# PA 標準：患者右側 = 影像左側（col 0-5），患者左側 = 影像右側（col 8-13）
# 格式：(row_start, row_end, col_start, col_end)
CHEST_REGIONS = {
    "right upper zone":  (0,  4,  0,  6),
    "right middle zone": (4,  9,  0,  6),
    "right lower zone":  (9,  14, 0,  6),
    "left upper zone":   (0,  4,  8,  14),
    "left middle zone":  (4,  9,  8,  14),
    "left lower zone":   (9,  14, 8,  14),
    "cardiac region":    (4,  10, 5,  9),
    "mediastinum":       (0,  6,  5,  9),
}

# ── System Prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are a radiologist assistant. Generate a concise chest X-ray report "
    "based only on the structured findings provided. "
    "Do not introduce any clinical finding not listed below."
)


def get_region_importances(heatmap: np.ndarray) -> list[dict]:
    """
    attention heatmap (14, 14) → top-3 해부 region + importance level。

    Parameters
    ----------
    heatmap : ndarray (14, 14)

    Returns
    -------
    list[{"name": str, "level": "high"|"moderate"}]  最多 3 個
    """
    scores = {}
    for name, (r0, r1, c0, c1) in CHEST_REGIONS.items():
        scores[name] = float(heatmap[r0:r1, c0:c1].mean())

    top3 = sorted(scores.items(), key=lambda x: -x[1])[:3]
    max_score = top3[0][1] if top3 else 1.0

    result = []
    for name, score in top3:
        rel = score / max_score if max_score > 0 else 0
        level = "high" if rel >= 0.70 else "moderate"
        result.append({"name": name, "level": level})
    return result


def format_findings(probs: np.ndarray) -> str:
    """
    14 個風險機率 → [FINDINGS] 文字區塊。

    Parameters
    ----------
    probs : ndarray (14,)

    Returns
    -------
    str
    """
    high, moderate, low = [], [], []
    no_finding_score = None

    for i, label in enumerate(LABELS_14):
        score = float(probs[i])
        if label == "No Finding":
            no_finding_score = score
            continue
        if score >= HIGH_THRESH:
            high.append(f"{label} ({score:.2f})")
        elif score >= MOD_THRESH:
            moderate.append(f"{label} ({score:.2f})")
        else:
            low.append(f"{label} ({score:.2f})")

    lines = ["[FINDINGS]"]
    lines.append("High risk (>=0.50): " + (", ".join(high) if high else "none"))
    lines.append("Moderate risk (0.20-0.49): " + (", ".join(moderate) if moderate else "none"))
    lines.append("Low/Absent (<0.20): " + (", ".join(low) if low else "none"))
    if no_finding_score is not None:
        lines.append(f"No Finding score: {no_finding_score:.2f}")
    return "\n".join(lines)


def format_regions(regions: list[dict]) -> str:
    """
    region list → [KEY REGIONS] 文字區塊。

    Parameters
    ----------
    regions : list[{"name": str, "level": str}]

    Returns
    -------
    str
    """
    lines = ["[KEY REGIONS]"]
    for r in regions:
        lines.append(f"{r['name']} ({r['level']})")
    return "\n".join(lines)


def build_user_message(probs: np.ndarray, heatmap: np.ndarray) -> str:
    """
    risk probs + attention heatmap → Phi-3 user message。

    Parameters
    ----------
    probs   : ndarray (14,)
    heatmap : ndarray (14, 14)

    Returns
    -------
    str
    """
    findings_text = format_findings(probs)
    regions = get_region_importances(heatmap)
    regions_text = format_regions(regions)
    return f"{findings_text}\n\n{regions_text}\n\nGenerate a radiology report:"


def build_target_report(record: dict) -> str:
    """
    cleaned_reports.jsonl 的一筆記錄 → 報告目標文字。

    Parameters
    ----------
    record : dict  含 findings, impression

    Returns
    -------
    str
    """
    findings  = record.get("findings", "").strip()
    impression = record.get("impression", "").strip()
    if findings and impression:
        return f"{findings}\n\nImpression: {impression}"
    return findings or impression


def load_reports(jsonl_path: Path) -> dict[str, dict]:
    """
    cleaned_reports.jsonl → {uid: record} dict。

    Parameters
    ----------
    jsonl_path : Path

    Returns
    -------
    dict[str, dict]
    """
    records = {}
    with open(jsonl_path) as f:
        for line in f:
            r = json.loads(line)
            records[r["uid"]] = r
    return records


@torch.no_grad()
def run_inference(model: torch.nn.Module, dataset: ChestXrayDataset,
                  device: torch.device, batch_size: int = 16) -> dict[str, dict]:
    """
    凍結 ViT 對整個 dataset 做推論，回傳每張影像的 probs + heatmap。

    Parameters
    ----------
    model   : ViTClassifier（已 .eval()）
    dataset : ChestXrayDataset
    device  : torch.device
    batch_size : int

    Returns
    -------
    dict[str, {"probs": ndarray(14,), "heatmap": ndarray(14,14)}]
        key = image_path（作為 uid proxy，後續透過 labels_csv 對應 uid）
    """
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=4, pin_memory=True)
    results = {}

    for batch_idx, (imgs, _) in enumerate(loader):
        imgs = imgs.to(device)
        logits, heatmaps = model.forward_with_attn(imgs)
        probs = torch.sigmoid(logits).cpu().numpy()
        heatmaps_np = heatmaps.cpu().numpy()

        start = batch_idx * batch_size
        for i in range(len(imgs)):
            global_idx = start + i
            if global_idx >= len(dataset):
                break
            img_path = dataset.image_paths[global_idx]
            results[img_path] = {
                "probs":   probs[i],
                "heatmap": heatmaps_np[i],
            }

        if (batch_idx + 1) % 20 == 0:
            print(f"  Processed {min((batch_idx+1)*batch_size, len(dataset))}/{len(dataset)}")

    return results


def generate_split(split: str, cfg: dict, model: torch.nn.Module,
                   device: torch.device, reports: dict[str, dict],
                   output_path: Path) -> int:
    """
    單一 split 的資料生成 → 寫入 JSONL。

    Parameters
    ----------
    split      : "train" | "val" | "test"
    cfg        : config dict
    model      : frozen ViTClassifier
    device     : torch.device
    reports    : {uid: record}
    output_path: Path

    Returns
    -------
    int  寫入筆數
    """
    dataset = ChestXrayDataset(
        labels_csv=cfg["data"]["labels_csv"],
        splits_json=cfg["data"]["splits_json"],
        split=split,
        image_size=cfg["data"]["image_size"],
        win_prefix=cfg["data"].get("win_prefix"),
        mnt_prefix=cfg["data"].get("mnt_prefix"),
    )

    # labels.csv 讀取 uid ↔ image_path 對應
    df = pd.read_csv(cfg["data"]["labels_csv"])
    df["image_path_fixed"] = (
        df["image_path"]
        .str.replace(WIN_PREFIX, MNT_PREFIX, regex=False)
        .str.replace("\\", "/", regex=False)
    )
    path_to_uid = dict(zip(df["image_path_fixed"], df["uid"]))

    print(f"\n[{split}] 推論 {len(dataset)} 張影像...")
    model.eval()
    inference_results = run_inference(model, dataset, device)

    written = 0
    skipped_no_report = 0

    with open(output_path, "w") as f:
        for img_path, result in inference_results.items():
            uid = path_to_uid.get(img_path)
            if uid is None or uid not in reports:
                skipped_no_report += 1
                continue

            report_text = build_target_report(reports[uid])
            if not report_text:
                skipped_no_report += 1
                continue

            user_msg = build_user_message(result["probs"], result["heatmap"])

            record = {
                "messages": [
                    {"role": "system",    "content": SYSTEM_PROMPT},
                    {"role": "user",      "content": user_msg},
                    {"role": "assistant", "content": report_text},
                ]
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1

    print(f"  ✓ 寫入 {written} 筆，跳過 {skipped_no_report} 筆（無報告）")
    return written


def main() -> None:
    """LLM 訓練資料準備主流程。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-trt", action="store_true",
                        help="使用 TRT FP16 engine（Step 2 完成後可啟用）")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Config ────────────────────────────────────────────────────────────────
    with open(VIT_CONFIG) as f:
        cfg = yaml.safe_load(f)

    # ── Device ────────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Model（凍結） ─────────────────────────────────────────────────────────
    if args.use_trt:
        raise NotImplementedError("TRT engine 推論路徑在 Step 2 完成後實作")

    print(f"Loading ViT checkpoint: {VIT_CKPT}")
    ckpt = torch.load(VIT_CKPT, map_location=device, weights_only=False)
    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"  Checkpoint epoch={ckpt['epoch']}  val_AUC={ckpt['val_mean_auc']:.4f}")

    # ── Reports ───────────────────────────────────────────────────────────────
    print(f"Loading reports: {REPORTS_JSONL}")
    reports = load_reports(REPORTS_JSONL)
    print(f"  {len(reports)} reports loaded")

    # ── 各 split 生成 ─────────────────────────────────────────────────────────
    total = 0
    for split in ("train", "val", "test"):
        out_path = OUTPUT_DIR / f"llm_{split}.jsonl"
        n = generate_split(split, cfg, model, device, reports, out_path)
        total += n
        print(f"  → {out_path}")

    print(f"\n完成：共 {total} 筆訓練資料")
    print(f"輸出目錄：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
