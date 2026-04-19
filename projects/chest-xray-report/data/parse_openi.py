# 用途：解析 OpenI Indiana University XML，產出分類器與 LLM 訓練所需檔案
# 執行：python parse_openi.py
#        python parse_openi.py --config config.yaml
#
# 輸出：
#   processed/labels.csv       — uid, image_path, Atelectasis, ..., No Finding (14+2 欄)
#   processed/reports.jsonl    — {uid, findings, impression, labels} (LLM 訓練用)
#   processed/splits.json      — {train:[uid,...], val:[uid,...], test:[uid,...]}
#   processed/stats.json       — 資料集統計

import argparse
import json
import random
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import pandas as pd
import yaml

CONFIG_FILE = Path(__file__).parent / "config.yaml"

# MeSH term → CheXNet 14 label 對應表
# OpenI MeSH 用 "Label/modifier" 格式，取 "/" 前的 prefix 比對
MESH_TO_LABEL = {
    "atelectasis":        "Atelectasis",
    "cardiomegaly":       "Cardiomegaly",
    "effusion":           "Effusion",
    "pleural effusion":   "Effusion",
    "infiltrate":         "Infiltration",
    "infiltration":       "Infiltration",
    "mass":               "Mass",
    "nodule":             "Nodule",
    "pneumonia":          "Pneumonia",
    "pneumothorax":       "Pneumothorax",
    "consolidation":      "Consolidation",
    "edema":              "Edema",
    "pulmonary edema":    "Edema",
    "emphysema":          "Emphysema",
    "fibrosis":           "Fibrosis",
    "pleural thickening": "Pleural Thickening",
    "thickening":         "Pleural Thickening",
    "hernia":             "Hernia",
    "normal":             "No Finding",
    "no indexing":        "No Finding",
}

LABELS_14 = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
    "Mass", "Nodule", "Pneumonia", "Pneumothorax",
    "Consolidation", "Edema", "Emphysema", "Fibrosis",
    "Pleural Thickening", "Hernia",
]


def load_config(path: Path = CONFIG_FILE) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def mesh_term_to_label(term: str) -> str | None:
    """MeSH term（可含 modifier）→ CheXNet label，無法對應回傳 None。"""
    key = term.lower().split("/")[0].strip()
    return MESH_TO_LABEL.get(key)


def parse_xml(xml_path: Path) -> list[dict]:
    """
    解析 ecgen-radiology.xml，每筆回傳：
    {uid, images, findings, impression, mesh_labels, label_vec}

    label_vec: dict {label: 0/1} for 14 CheXNet labels + No Finding
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    records = []
    for citation in root.findall(".//eCitation"):
        uid_elem = citation.find("uId")
        if uid_elem is None:
            continue
        uid = uid_elem.get("id", "").strip()

        # ── 取 MeSH labels ─────────────────────────────────────────────
        mesh_terms = set()
        mesh_elem = citation.find("MeSH")
        if mesh_elem is not None:
            for child in mesh_elem:
                text = (child.text or "").strip()
                if text:
                    mesh_terms.add(text)

        mapped_labels = set()
        for term in mesh_terms:
            label = mesh_term_to_label(term)
            if label:
                mapped_labels.add(label)

        # 若沒有任何病理標籤 → No Finding
        has_pathology = bool(mapped_labels - {"No Finding"})
        if not has_pathology:
            mapped_labels.add("No Finding")

        label_vec = {lbl: int(lbl in mapped_labels) for lbl in LABELS_14}
        label_vec["No Finding"] = int("No Finding" in mapped_labels)

        # ── 取報告文字 ──────────────────────────────────────────────────
        findings   = ""
        impression = ""
        for abstract_text in citation.findall(".//AbstractText"):
            label_attr = abstract_text.get("Label", "").upper()
            text = (abstract_text.text or "").strip()
            if label_attr == "FINDINGS":
                findings = text
            elif label_attr == "IMPRESSION":
                impression = text

        # ── 取影像檔名 ──────────────────────────────────────────────────
        images = []
        for fig in citation.findall(".//parentImage"):
            img_id = fig.get("id", "")
            if img_id:
                images.append(img_id + ".png")

        records.append({
            "uid":          uid,
            "images":       images,
            "findings":     findings,
            "impression":   impression,
            "mesh_labels":  sorted(mesh_terms),
            "label_vec":    label_vec,
        })

    return records


def make_splits(uids: list[str], cfg: dict, seed: int = 42) -> dict:
    rng = random.Random(seed)
    shuffled = uids[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * cfg["train"])
    n_val   = int(n * cfg["val"])
    return {
        "train": shuffled[:n_train],
        "val":   shuffled[n_train: n_train + n_val],
        "test":  shuffled[n_train + n_val:],
    }


def save_outputs(records: list[dict], cfg: dict) -> None:
    out_dir = Path(cfg["dataset"]["processed_dir"])
    img_dir = Path(cfg["dataset"]["images_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    min_tokens = cfg["dataset"].get("min_report_tokens", 20)

    # ── labels.csv ─────────────────────────────────────────────────────
    rows = []
    for r in records:
        # 取第一張正面影像（frontal，無 _lat 字串）
        frontal = next(
            (img for img in r["images"] if "_lat" not in img.lower()), None
        ) or (r["images"][0] if r["images"] else "")

        row = {
            "uid":        r["uid"],
            "image_path": str(img_dir / frontal) if frontal else "",
            **r["label_vec"],
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = out_dir / "labels.csv"
    df.to_csv(csv_path, index=False)
    print(f"[labels.csv]  {len(df)} rows → {csv_path}")

    # ── reports.jsonl (LLM 訓練用，過濾太短的 report) ──────────────────
    llm_records = []
    skipped = 0
    for r in records:
        combined = (r["findings"] + " " + r["impression"]).split()
        if len(combined) < min_tokens:
            skipped += 1
            continue
        active_labels = [lbl for lbl, v in r["label_vec"].items() if v == 1]
        llm_records.append({
            "uid":        r["uid"],
            "findings":   r["findings"],
            "impression": r["impression"],
            "labels":     active_labels,
        })

    jsonl_path = out_dir / "reports.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rec in llm_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[reports.jsonl] {len(llm_records)} records ({skipped} skipped) → {jsonl_path}")

    # ── splits.json ────────────────────────────────────────────────────
    all_uids = [r["uid"] for r in records]
    splits   = make_splits(all_uids, cfg["dataset"], cfg["dataset"]["split"].get("seed", 42))
    splits_path = out_dir / "splits.json"
    with open(splits_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
    print(f"[splits.json]  train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])} → {splits_path}")

    # ── stats.json ─────────────────────────────────────────────────────
    label_counts = defaultdict(int)
    for r in records:
        for lbl, v in r["label_vec"].items():
            if v:
                label_counts[lbl] += 1

    stats = {
        "total": len(records),
        "llm_eligible": len(llm_records),
        "label_counts": dict(sorted(label_counts.items(), key=lambda x: -x[1])),
    }
    stats_path = out_dir / "stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print("\n[Label distribution]")
    for lbl, cnt in stats["label_counts"].items():
        pct = cnt / len(records) * 100
        bar = "#" * int(pct / 2)
        print(f"  {lbl:<20} {cnt:>5}  ({pct:5.1f}%)  {bar}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse OpenI XML → labels.csv + reports.jsonl")
    parser.add_argument("--config", type=str, default=str(CONFIG_FILE))
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    xml_path = Path(cfg["dataset"]["raw_dir"]) / cfg["dataset"]["xml_file"]

    if not xml_path.exists():
        print(f"[ERROR] XML not found: {xml_path}")
        print("  See data/download_note.md for download instructions.")
        return

    print(f"Parsing {xml_path} ...")
    records = parse_xml(xml_path)
    print(f"Parsed {len(records)} citations.")

    save_outputs(records, cfg)
    print("\nDone.")


if __name__ == "__main__":
    main()
