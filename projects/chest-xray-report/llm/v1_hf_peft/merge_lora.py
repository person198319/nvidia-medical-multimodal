# 用途：將 LoRA adapter 合併進 base model，輸出完整權重
# 執行：python merge_lora.py

import os
import logging
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HOME", "E:/claude/hf_cache")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
logger = logging.getLogger(__name__)

LLM_DIR    = Path(__file__).parent
CKPT_DIR   = Path("E:/claude/nvidia-medical-stack/models/checkpoints/chest-xray-llm")
ADAPTER_PATH = CKPT_DIR / "best"
MERGED_PATH  = CKPT_DIR / "merged"


def main():
    import yaml
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    with open(LLM_DIR / "config.yaml") as f:
        cfg = yaml.safe_load(f)

    model_name = cfg["model"]["name"]
    dtype = getattr(torch, cfg["model"]["torch_dtype"])

    logger.info(f"Loading base model: {model_name}")
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
        device_map="cpu",      # CPU merge，避免 VRAM 不足
        trust_remote_code=False,
    )

    logger.info(f"Loading LoRA adapter: {ADAPTER_PATH}")
    model = PeftModel.from_pretrained(base_model, str(ADAPTER_PATH))

    logger.info("Merging LoRA weights into base model...")
    model = model.merge_and_unload()

    logger.info(f"Saving merged model → {MERGED_PATH}")
    MERGED_PATH.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(MERGED_PATH))

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    tokenizer.save_pretrained(str(MERGED_PATH))

    size_gb = sum(p.stat().st_size for p in MERGED_PATH.rglob("*") if p.is_file()) / 1024**3
    logger.info(f"Done. Merged model size: {size_gb:.1f} GB  →  {MERGED_PATH}")


if __name__ == "__main__":
    main()
