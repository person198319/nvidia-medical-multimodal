# 用途：OpenI 報告資料集，label list → chat template → tokenized training pairs
# 執行（smoke test）：python dataset.py

import json
import os
from pathlib import Path

os.environ.setdefault("HF_HOME", "E:/claude/hf_cache")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

LLM_DIR = Path(__file__).parent

SYSTEM_PROMPT = (
    "You are a radiologist assistant. "
    "Given a list of conditions detected by an AI chest X-ray classifier (DenseNet-121), "
    "generate a structured radiology report with FINDINGS and IMPRESSION sections. "
    "Always include appropriate clinical hedging language."
)


def build_user_prompt(labels: list[str]) -> str:
    """
    DenseNet-121 輸出標籤 → user prompt 文字。

    Parameters
    ----------
    labels : list[str]
        正向標籤清單，例如 ["Cardiomegaly", "Effusion"]
        若清單只含 "No Finding" 或為空，表示正常胸腔影像。

    Returns
    -------
    str
    """
    if not labels or labels == ["No Finding"]:
        condition_str = "No significant findings detected (No Finding)"
    else:
        pathologies = [l for l in labels if l != "No Finding"]
        condition_str = ", ".join(pathologies)

    return (
        "Generate a radiology report for a chest X-ray with the following "
        "AI-detected findings:\n\n"
        f"Detected conditions: {condition_str}\n\n"
        "Write the FINDINGS and IMPRESSION sections."
    )


def build_assistant_response(findings: str, impression: str) -> str:
    """
    findings + impression → assistant 回應格式。

    Parameters
    ----------
    findings : str
    impression : str

    Returns
    -------
    str
    """
    parts = []
    if findings:
        parts.append(f"FINDINGS: {findings}")
    if impression:
        parts.append(f"IMPRESSION: {impression}")
    return "\n\n".join(parts) if parts else "IMPRESSION: No acute cardiopulmonary findings."


class OpenIReportDataset(Dataset):
    """
    OpenI 多標籤報告資料集。

    每筆樣本為 Phi-3.5-mini chat template 格式：
    system + user (labels) + assistant (findings + impression)。

    prompt tokens 的 labels 設為 -100（不計算 loss）。

    Parameters
    ----------
    reports_jsonl : str | Path
    splits_json : str | Path
    split : str
        "train" | "val" | "test"
    tokenizer : AutoTokenizer
    max_length : int
    """

    def __init__(
        self,
        reports_jsonl: str | Path,
        splits_json: str | Path,
        split: str,
        tokenizer,
        max_length: int = 768,
    ):
        self.tokenizer  = tokenizer
        self.max_length = max_length

        with open(splits_json) as f:
            splits = json.load(f)
        valid_uids = set(splits[split])

        self.samples = []
        with open(reports_jsonl, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                if rec["uid"] not in valid_uids:
                    continue
                self.samples.append(rec)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        rec = self.samples[idx]
        user_prompt = build_user_prompt(rec["labels"])
        assistant   = build_assistant_response(rec["findings"], rec["impression"])

        messages = [
            {"role": "system",    "content": SYSTEM_PROMPT},
            {"role": "user",      "content": user_prompt},
            {"role": "assistant", "content": assistant},
        ]

        # Full conversation tokenization
        full_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )

        # Prompt-only tokenization（用來確定 mask 邊界）
        prompt_messages = messages[:2]
        prompt_text = self.tokenizer.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True
        )

        full_enc   = self.tokenizer(full_text,   truncation=True,
                                    max_length=self.max_length, return_tensors="pt")
        prompt_enc = self.tokenizer(prompt_text, truncation=True,
                                    max_length=self.max_length, return_tensors="pt")

        input_ids  = full_enc["input_ids"].squeeze(0)
        labels     = input_ids.clone()
        prompt_len = prompt_enc["input_ids"].shape[1]
        labels[:prompt_len] = -100   # mask prompt，只對 response 計算 loss

        return {
            "input_ids":      input_ids,
            "attention_mask": full_enc["attention_mask"].squeeze(0),
            "labels":         labels,
        }


class DataCollatorForReport:
    """Dynamic padding collator for variable-length report sequences."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, batch: list[dict]) -> dict:
        max_len = max(x["input_ids"].shape[0] for x in batch)

        input_ids_list, attn_list, labels_list = [], [], []
        for x in batch:
            pad_len = max_len - x["input_ids"].shape[0]
            input_ids_list.append(
                torch.cat([x["input_ids"],
                           torch.full((pad_len,), self.pad_token_id)])
            )
            attn_list.append(
                torch.cat([x["attention_mask"], torch.zeros(pad_len, dtype=torch.long)])
            )
            labels_list.append(
                torch.cat([x["labels"], torch.full((pad_len,), -100)])
            )

        return {
            "input_ids":      torch.stack(input_ids_list),
            "attention_mask": torch.stack(attn_list),
            "labels":         torch.stack(labels_list),
        }


# ── Smoke Test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import yaml

    cfg_path = LLM_DIR / "config.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model"]["name"], trust_remote_code=False
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    collator = DataCollatorForReport(tokenizer.pad_token_id)

    for split in ("train", "val"):
        ds = OpenIReportDataset(
            reports_jsonl=cfg["data"]["reports_jsonl"],
            splits_json=cfg["data"]["splits_json"],
            split=split,
            tokenizer=tokenizer,
            max_length=cfg["data"]["max_length"],
        )
        loader = DataLoader(ds, batch_size=4, collate_fn=collator, shuffle=False)
        batch  = next(iter(loader))
        ids    = batch["input_ids"]
        lbls   = batch["labels"]
        masked = (lbls == -100).sum().item()
        total  = lbls.numel()
        print(f"  {split:5s}  n={len(ds):4d}  input_ids={tuple(ids.shape)}"
              f"  masked={masked}/{total} ({masked/total*100:.0f}%)")

        # 印出第一筆的 prompt/response 文字
        sample = ds[0]
        resp_start = (sample["labels"] != -100).nonzero(as_tuple=True)[0][0].item()
        resp_ids = sample["input_ids"][resp_start:]
        print(f"    Response preview: {tokenizer.decode(resp_ids[:40]).strip()!r}")

    print("Dataset smoke test passed.")
