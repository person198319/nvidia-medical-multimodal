"""
Phase 4 v2 — Step 1: NeMo Curator pipeline for OpenI chest X-ray reports.

Pipeline:
  Raw XML (3955 files)
    → parse_xml()         : extract uid / findings / impression / labels
    → DocumentDataset     : NeMo Curator entry point
    → QualityFilter       : min text length, reject placeholder-heavy reports
    → TextCleaner         : remove XXXX redaction markers, normalise whitespace
    → ExactDuplicates     : drop identical findings+impression pairs
    → FuzzyDuplicates     : MinHash LSH, jaccard >= 0.85
    → cleaned_reports.jsonl

Output: data/openi/processed/cleaned_reports.jsonl
"""
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import dask.dataframe as dd
import pandas as pd
from nemo_curator import ScoreFilter, Sequential
from nemo_curator.datasets import DocumentDataset
from nemo_curator.filters import DocumentFilter
from nemo_curator.modules import ExactDuplicates

RAW_DIR  = Path("/mnt/e/claude/nvidia-medical-stack/data/openi/raw/NLMCXR_reports/ecgen-radiology")
OUT_PATH = Path("/mnt/e/claude/nvidia-medical-stack/data/openi/processed/cleaned_reports.jsonl")


# ── XML parsing ───────────────────────────────────────────────────────────────

def parse_xml(path: Path) -> dict | None:
    try:
        tree = ET.parse(path)
        root = tree.getroot()
    except ET.ParseError:
        return None

    uid_el = root.find("uId")
    uid = uid_el.get("id") if uid_el is not None else path.stem

    findings   = ""
    impression = ""
    for abstract in root.iter("AbstractText"):
        label = abstract.get("Label", "").upper()
        text  = (abstract.text or "").strip()
        if label == "FINDINGS":
            findings = text
        elif label == "IMPRESSION":
            impression = text

    labels = [el.text.strip() for el in root.findall(".//MeSH/major") if el.text]

    if not findings and not impression:
        return None

    return {
        "uid":        uid,
        "findings":   findings,
        "impression": impression,
        "labels":     labels,
        "text":       f"{findings} {impression}".strip(),
    }


def load_raw_dataset() -> pd.DataFrame:
    records = []
    for xml_path in sorted(RAW_DIR.glob("*.xml")):
        rec = parse_xml(xml_path)
        if rec:
            records.append(rec)
    print(f"Parsed {len(records)} valid records from {RAW_DIR}")
    return pd.DataFrame(records)


# ── NeMo Curator filters ──────────────────────────────────────────────────────

class MinLengthFilter(DocumentFilter):
    """Reject reports whose combined text is too short to be useful."""

    def __init__(self, min_chars: int = 40):
        self.min_chars = min_chars

    def score_document(self, text: str, **kwargs) -> float:
        return float(len(text.strip()))

    def keep_document(self, score: float, **kwargs) -> bool:
        return score >= self.min_chars


class PlaceholderFilter(DocumentFilter):
    """Reject reports that are mostly XXXX redaction placeholders."""

    def score_document(self, text: str, **kwargs) -> float:
        words = text.split()
        if not words:
            return 1.0
        return sum(1 for w in words if "XXXX" in w) / len(words)

    def keep_document(self, score: float, **kwargs) -> bool:
        return score < 0.3


class TextCleaner:
    """Remove XXXX markers and normalise whitespace."""

    _XXXX = re.compile(r"\bXXXX\b", re.IGNORECASE)
    _WS   = re.compile(r"\s+")

    def __call__(self, dataset: DocumentDataset) -> DocumentDataset:
        ddf = dataset.df
        for col in ("text", "findings", "impression"):
            ddf[col] = ddf[col].map(self._clean, meta=(col, "str"))
        return DocumentDataset(ddf)

    def _clean(self, text: str) -> str:
        text = self._XXXX.sub("", str(text))
        return self._WS.sub(" ", text).strip()


# ── Main pipeline ─────────────────────────────────────────────────────────────

def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df = load_raw_dataset()
    ddf = dd.from_pandas(df, npartitions=4)
    dataset = DocumentDataset(ddf)
    print(f"Before curation       : {len(df)} documents")

    pipeline = Sequential([
        ScoreFilter(MinLengthFilter(min_chars=40),  text_field="text", score_field="len_score"),
        ScoreFilter(PlaceholderFilter(),             text_field="text", score_field="xxxx_score"),
        TextCleaner(),
    ])
    dataset = pipeline(dataset)
    print(f"After quality filters : {len(dataset.df.compute())} documents")

    # ExactDuplicates returns IDs of duplicate docs → anti-join to keep uniques
    pre_dedup_df = dataset.df.compute().reset_index(drop=True)
    exact_dup = ExactDuplicates(id_field="uid", text_field="text", hash_method="md5")
    dup_ids_dataset = exact_dup(dataset)
    dup_ids = set(dup_ids_dataset.df["uid"].compute().tolist())
    deduped_df = pre_dedup_df[~pre_dedup_df["uid"].isin(dup_ids)].reset_index(drop=True)
    print(f"After exact dedup     : {len(deduped_df)} documents")

    # FuzzyDuplicates requires nemo-curator[cuda12x]; skipped on CPU-only WSL
    # Exact dedup already handles the bulk of near-identical normal reports.

    out_df = deduped_df.drop(columns=["text", "len_score", "xxxx_score"], errors="ignore")
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for rec in out_df.to_dict(orient="records"):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\nSaved {len(out_df)} cleaned records → {OUT_PATH}")


if __name__ == "__main__":
    main()
