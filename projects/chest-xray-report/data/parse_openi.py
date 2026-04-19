# 用途：解析 OpenI Indiana University 個別 XML 檔，產出分類器與 LLM 訓練所需檔案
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

# MeSH major term → CheXNet 14 label
# OpenI 使用 "label/modifier" 格式，取 "/" 前 prefix 比對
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


def mesh_to_label(term: str) -> str | None:
    key = term.lower().split("/")[0].strip()
    return MESH_TO_LABEL.get(key)


def parse_single_xml(xml_path: Path) -> dict | None:
    """
    解析單一 eCitation XML，回傳：
    {uid, images, findings, impression, mesh_labels, label_vec}
    解析失敗回傳 None。
    """
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except ET.ParseError:
        return None

    uid_elem = root.find("uId")
    uid = uid_elem.get("id", xml_path.stem) if uid_elem is not None else xml_path.stem

    # ── MeSH labels ────────────────────────────────────────────────────
    mesh_terms = set()
    for elem in root.findall(".//MeSH/major"):
        text = (elem.text or "").strip()
        if text:
            mesh_terms.add(text)
    for elem in root.findall(".//MeSH/automatic"):
        text = (elem.text or "").strip()
        if text:
            mesh_terms.add(text)

    mapped = set()
    for term in mesh_terms:
        lbl = mesh_to_label(term)
        if lbl:
            mapped.add(lbl)

    has_pathology = bool(mapped - {"No Finding"})
    if not has_pathology:
        mapped.add("No Finding")

    label_vec = {lbl: int(lbl in mapped) for lbl in LABELS_14}
    label_vec["No Finding"] = int("No Finding" in mapped)

    # ── 報告文字 ────────────────────────────────────────────────────────
    findings = impression = ""
    for elem in root.findall(".//AbstractText"):
        label_attr = elem.get("Label", "").upper()
        text = (elem.text or "").strip()
        if label_attr == "FINDINGS":
            findings = text
        elif label_attr == "IMPRESSION":
            impression = text

    # ── 影像檔名（parentImage id） ─────────────────────────────────────
    images = []
    for fig in root.findall(".//parentImage"):
        img_id = fig.get("id", "")
        if img_id:
            images.append(img_id + ".png")

    return {
        "uid":        uid,
        "images":     images,
        "findings":   findings,
        "impression": impression,
        "mesh_terms": sorted(mesh_terms),
        "label_vec":  label_vec,
    }


def parse_all(xml_dir: Path) -> list[dict]:
    xml_files = sorted(xml_dir.glob("*.xml"))
    print(f"Found {len(xml_files)} XML files in {xml_dir}")

    records, failed = [], 0
    for f in xml_files:
        rec = parse_single_xml(f)
        if rec:
            records.append(rec)
        else:
            failed += 1

    if failed:
        print(f"  Warning: {failed} files failed to parse")
    return records


def make_splits(uids: list[str], split_cfg: dict) -> dict:
    rng = random.Random(split_cfg.get("seed", 42))
    shuffled = uids[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * split_cfg["train"])
    n_val   = int(n * split_cfg["val"])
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
    print(f"[labels.csv]    {len(df)} rows → {csv_path}")

    # ── reports.jsonl (LLM 訓練用) ─────────────────────────────────────
    llm_records, skipped = [], 0
    for r in records:
        n_words = len((r["findings"] + " " + r["impression"]).split())
        if n_words < min_tokens:
            skipped += 1
            continue
        active = [lbl for lbl, v in r["label_vec"].items() if v == 1]
        llm_records.append({
            "uid":        r["uid"],
            "findings":   r["findings"],
            "impression": r["impression"],
            "labels":     active,
        })

    jsonl_path = out_dir / "reports.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rec in llm_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[reports.jsonl] {len(llm_records)} records ({skipped} skipped short) → {jsonl_path}")

    # ── splits.json ────────────────────────────────────────────────────
    splits = make_splits([r["uid"] for r in records], cfg["dataset"]["split"])
    splits_path = out_dir / "splits.json"
    with open(splits_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
    print(f"[splits.json]   train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])} → {splits_path}")

    # ── stats.json ─────────────────────────────────────────────────────
    label_counts: dict[str, int] = defaultdict(int)
    for r in records:
        for lbl, v in r["label_vec"].items():
            if v:
                label_counts[lbl] += 1

    stats = {
        "total":        len(records),
        "llm_eligible": len(llm_records),
        "label_counts": dict(sorted(label_counts.items(), key=lambda x: -x[1])),
    }
    with open(out_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print("\n[Label distribution]")
    for lbl, cnt in stats["label_counts"].items():
        pct = cnt / len(records) * 100
        bar = "#" * int(pct / 2)
        print(f"  {lbl:<20} {cnt:>5}  ({pct:5.1f}%)  {bar}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse OpenI XMLs → labels.csv + reports.jsonl")
    parser.add_argument("--config", type=str, default=str(CONFIG_FILE))
    args = parser.parse_args()

    cfg      = load_config(Path(args.config))
    xml_dir  = Path(cfg["dataset"]["raw_dir"]) / "ecgen-radiology"

    if not xml_dir.exists():
        print(f"[ERROR] XML dir not found: {xml_dir}")
        print("  See data/download_note.md for download instructions.")
        return

    records = parse_all(xml_dir)
    print(f"Parsed {len(records)} records.")
    save_outputs(records, cfg)
    print("\nDone.")


if __name__ == "__main__":
    main()
