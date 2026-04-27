# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：FL 資料載入工具
#   - load_site_image_dataset：從 fl_splits.json 讀取指定 site 的 image paths + labels
#   - load_site_report_dataset：從 nemo/train.jsonl 讀取 report 訓練資料
#   - ChestXrayImageDataset：PyTorch Dataset，讀取 PNG + 14 labels
#   - ChestXrayReportDataset：PyTorch Dataset，causal LM 格式（只算 output tokens 的 loss）

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

logger = logging.getLogger(__name__)

# 14 個 label 的固定順序（與 labels.csv 欄位一致）
LABEL_COLS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
    "Mass", "Nodule", "Pneumonia", "Pneumothorax",
    "Consolidation", "Edema", "Emphysema", "Fibrosis",
    "Pleural Thickening", "Hernia",
]


def load_site_splits(fl_splits_path: str, site_name: str) -> Tuple[List[str], List[str]]:
    """
    從 fl_splits.json 讀取指定 site 的 train/val UID 列表。

    Parameters
    ----------
    fl_splits_path : str
        fl_splits.json 的路徑（由 prepare_fl_splits.py 產生）
    site_name : str
        NVFlare site 名稱，如 "site-1"

    Returns
    -------
    train_uids : List[str]
    val_uids : List[str]
    """
    with open(fl_splits_path, "r") as f:
        splits = json.load(f)

    if site_name not in splits:
        raise ValueError(f"site '{site_name}' not found in {fl_splits_path}. "
                         f"Available: {list(splits.keys())}")

    train_uids = splits[site_name].get("train", [])
    val_uids   = splits[site_name].get("val", [])
    logger.info(f"[{site_name}] Loaded {len(train_uids)} train / {len(val_uids)} val UIDs")
    return train_uids, val_uids


class ChestXrayImageDataset(Dataset):
    """
    胸部 X-ray 圖像 Dataset（多標籤分類）。

    Parameters
    ----------
    uids : List[str]
        要使用的病例 UID 列表
    labels_csv : str
        labels.csv 路徑（欄位：uid, image_path, Atelectasis, ...）
    images_dir : str
        圖像根目錄（container 內為 /data/data/openi/images）
    augment : bool
        是否套用隨機增強（訓練用 True，驗證用 False）

    Returns
    -------
    dict with keys:
        "image" : Tensor [3, 224, 224]
        "label" : Tensor [14] float
        "uid"   : str
    """

    # ImageNet 正規化（DenseNet-121 pretrained 用）
    _MEAN = [0.485, 0.456, 0.406]
    _STD  = [0.229, 0.224, 0.225]

    def __init__(
        self,
        uids: List[str],
        labels_csv: str,
        images_dir: str,
        augment: bool = False,
    ):
        df = pd.read_csv(labels_csv)
        # 只保留指定 UID 且 image_path 非空的資料
        df = df[df["uid"].isin(uids) & df["image_path"].notna()].reset_index(drop=True)
        if len(df) == 0:
            raise ValueError(f"No matching UIDs found in {labels_csv}")

        self.df         = df
        self.images_dir = Path(images_dir)
        self.uids       = df["uid"].tolist()
        self.labels     = df[LABEL_COLS].values.astype(np.float32)  # [N, 14]

        # 訓練增強：隨機翻轉 + 旋轉；驗證只做 resize + normalize
        if augment:
            self.transform = transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.RandomCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(10),
                transforms.ToTensor(),
                transforms.Normalize(self._MEAN, self._STD),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(self._MEAN, self._STD),
            ])

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict:
        row       = self.df.iloc[idx]
        uid       = row["uid"]
        img_path  = row["image_path"]

        # labels.csv 可能儲存 Windows 絕對路徑（含反斜線），在 Linux 上必須先正規化
        # 也處理 NaN/float 的情況：改為用 uid 推測檔名
        if not isinstance(img_path, str):
            img_path = str(uid)  # fallback to uid as filename stem
        img_name  = Path(img_path.replace("\\", "/")).name
        full_path = self.images_dir / img_name
        if not full_path.exists():
            # fallback：把 labels.csv 的 image_path 正規化後當相對路徑
            full_path = self.images_dir.parent / Path(img_path.replace("\\", "/"))

        img = Image.open(full_path).convert("RGB")
        img = self.transform(img)

        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return {"image": img, "label": label, "uid": uid}


class ChestXrayReportDataset(Dataset):
    """
    LoRA 訓練用 Dataset，格式符合 causal LM（只計算 output token 的 loss）。

    nemo/train.jsonl 格式：
        {"input": "<|system|>...<|user|>...<|assistant|>\n", "output": "FINDINGS: ..."}

    訓練時 input+output 拼接後作為完整序列，loss mask 只覆蓋 output 部分。

    Parameters
    ----------
    uids : List[str]
        要使用的 UID 列表（用來過濾 train.jsonl）
    report_jsonl : str
        nemo/train.jsonl 路徑（原始格式）或 reports.jsonl 路徑
    tokenizer : transformers.PreTrainedTokenizer
        Phi-3-mini tokenizer
    max_length : int
        最大序列長度（預設 1024）
    condition_texts : Optional[Dict[str, str]]
        UID -> condition text 的對應，由 DenseNet 推論結果覆蓋原始 user prompt
        若為 None，則直接使用 jsonl 中的 input 欄位

    Returns
    -------
    dict with keys:
        "input_ids"      : Tensor [max_length] long
        "attention_mask" : Tensor [max_length] long
        "labels"         : Tensor [max_length] long（input 部分為 -100）
    """

    def __init__(
        self,
        uids: List[str],
        report_jsonl: str,
        tokenizer,
        max_length: int = 1024,
        condition_texts: Optional[Dict[str, str]] = None,
    ):
        uid_set = set(uids)
        self.samples        = []
        self.tokenizer      = tokenizer
        self.max_length     = max_length
        self.condition_texts = condition_texts or {}

        with open(report_jsonl, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                # 支援 nemo/train.jsonl（有 input/output）和 reports.jsonl（有 uid/findings）
                uid = item.get("uid", "")
                # uid 為空（JSONL 無 uid 欄位）時不過濾；有 uid 但不在 uid_set 才跳過
                if uid_set and uid and uid not in uid_set:
                    continue
                self.samples.append(item)

        logger.info(f"ReportDataset: {len(self.samples)} samples loaded")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        item = self.samples[idx]
        uid  = item.get("uid", "")

        # 如果有 DenseNet condition text，替換 user prompt 中的病灶描述
        if uid in self.condition_texts and "input" in item:
            cond = self.condition_texts[uid]
            # 替換 <|user|> 區塊的內容（Phi-3 格式）
            input_text = _replace_condition_in_prompt(item["input"], cond)
        else:
            input_text = item.get("input", "")

        output_text = item.get("output", item.get("findings", ""))

        # 拼接完整序列
        full_text   = input_text + output_text
        input_enc   = self.tokenizer(
            input_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        )
        full_enc    = self.tokenizer(
            full_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
        )

        input_ids      = full_enc["input_ids"].squeeze(0)       # [max_length]
        attention_mask = full_enc["attention_mask"].squeeze(0)  # [max_length]

        # loss mask：input 部分設為 -100，只計算 output 部分的 loss
        input_len = input_enc["input_ids"].shape[1]
        labels    = input_ids.clone()
        labels[:input_len] = -100  # 不計算 prompt 的 loss

        return {
            "input_ids":      input_ids,
            "attention_mask": attention_mask,
            "labels":         labels,
        }


def _replace_condition_in_prompt(prompt: str, condition_text: str) -> str:
    """
    將 Phi-3 格式 prompt 中的 <|user|> 區塊替換為 DenseNet 生成的 condition text。

    Parameters
    ----------
    prompt : str
        原始 input（含 <|system|>...<|user|>...<|assistant|>\\n）
    condition_text : str
        DenseNet 推論出的 label 文字，如 "Atelectasis, Cardiomegaly"

    Returns
    -------
    str : 替換後的 prompt
    """
    user_tag   = "<|user|>"
    assist_tag = "<|assistant|>"

    if user_tag not in prompt or assist_tag not in prompt:
        return prompt  # 格式不符則不修改

    # 找 system 段落（<|system|> 到 <|user|> 之間）
    sys_end    = prompt.index(user_tag)
    sys_part   = prompt[:sys_end + len(user_tag)]
    assist_idx = prompt.index(assist_tag)
    assist_end = prompt[assist_idx:]  # 保留 <|assistant|>\n

    # 重新組成：system + user(condition) + assistant header
    new_prompt = (
        sys_part
        + f"\nGenerate a radiology report for the following findings: {condition_text}<|end|>\n"
        + assist_end
    )
    return new_prompt
