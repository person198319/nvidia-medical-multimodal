"""
Phase 4 v2 — Step 2: Convert cleaned_reports.jsonl → NeMo SFT format.
Reads splits.json to preserve train/val/test split.
Output: data/openi/processed/nemo/{train,val,test}.jsonl

NeMo SFT format: {"input": "<prompt>", "output": "<response>"}
Prompt uses Phi-3-mini chat template tokens.
"""
import json
from pathlib import Path

REPORTS_JSONL = "/mnt/e/claude/nvidia-medical-stack/data/openi/processed/cleaned_reports.jsonl"
SPLITS_JSON   = "/mnt/e/claude/nvidia-medical-stack/data/openi/processed/splits.json"
OUT_DIR       = Path("/mnt/e/claude/nvidia-medical-stack/data/openi/processed/nemo")

SYSTEM_PROMPT = (
    "You are a radiologist assistant. "
    "Given a list of conditions detected by an AI chest X-ray classifier (DenseNet-121), "
    "generate a structured radiology report with FINDINGS and IMPRESSION sections. "
    "Always include appropriate clinical hedging language."
)


def build_input(labels: list) -> str:
    if not labels or labels == ["normal"]:
        condition_str = "No significant findings detected (No Finding)"
    else:
        pathologies = [l for l in labels if l != "normal"]
        condition_str = ", ".join(pathologies) if pathologies else "No significant findings detected (No Finding)"

    return (
        f"<|system|>\n{SYSTEM_PROMPT}<|end|>\n"
        f"<|user|>\n"
        f"Generate a radiology report for a chest X-ray with the following "
        f"AI-detected findings:\n\nDetected conditions: {condition_str}\n\n"
        f"Write the FINDINGS and IMPRESSION sections.<|end|>\n"
        f"<|assistant|>\n"
    )


def build_output(findings: str, impression: str) -> str:
    parts = []
    if findings:
        parts.append(f"FINDINGS: {findings}")
    if impression:
        parts.append(f"IMPRESSION: {impression}")
    return "\n\n".join(parts) if parts else "IMPRESSION: No acute cardiopulmonary findings."


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(SPLITS_JSON) as f:
        splits = json.load(f)
    split_map = {uid: split for split, uids in splits.items() for uid in uids}

    records: dict[str, list] = {s: [] for s in splits}
    with open(REPORTS_JSONL, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            split = split_map.get(rec["uid"])
            if split is None:
                continue
            records[split].append({
                "input":  build_input(rec["labels"]),
                "output": build_output(rec["findings"], rec["impression"]),
            })

    for split_name, rows in records.items():
        out_path = OUT_DIR / f"{split_name}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{split_name:5s}: {len(rows):4d} samples → {out_path}")


if __name__ == "__main__":
    main()
