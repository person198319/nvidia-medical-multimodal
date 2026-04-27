# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：Phase 7-b Step 5a — LoRA adapter 合併進 Phi-3-mini base model
#       在 NeMo container 內執行（CPU merge，避免 RoPE 相容性問題）
#
# 執行：python /workspace/scripts/merge_lora.py（容器內）

import logging
import os
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)

MODEL_NAME   = "microsoft/Phi-3-mini-4k-instruct"
ADAPTER_PATH = Path("/workspace/data/models/checkpoints/chest-xray-vit-llm/best")
MERGED_PATH  = Path("/workspace/data/models/checkpoints/chest-xray-vit-llm/merged")


def main() -> None:
    """LoRA adapter → merged Phi-3 全量模型。"""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    log.info(f"Base model : {MODEL_NAME}")
    log.info(f"Adapter    : {ADAPTER_PATH}")
    log.info(f"Output     : {MERGED_PATH}")

    # CPU merge：3.8B × bf16 ≈ 7.7 GB，48GB RAM 足夠
    log.info("Loading base model on CPU...")
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
    )

    log.info("Loading LoRA adapter...")
    model = PeftModel.from_pretrained(base, str(ADAPTER_PATH))

    log.info("Merging LoRA weights...")
    model = model.merge_and_unload()

    log.info("Saving merged model...")
    MERGED_PATH.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(MERGED_PATH), safe_serialization=True)

    tokenizer = AutoTokenizer.from_pretrained(str(ADAPTER_PATH), trust_remote_code=True)
    tokenizer.save_pretrained(str(MERGED_PATH))

    size_gb = sum(p.stat().st_size for p in MERGED_PATH.rglob("*") if p.is_file()) / 1024 ** 3
    log.info(f"Done.  merged model: {size_gb:.1f} GB  →  {MERGED_PATH}")


if __name__ == "__main__":
    main()
