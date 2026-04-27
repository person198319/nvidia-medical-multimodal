"""
Phase 5 — LoRA adapter merge: 將 PEFT adapter 合併進 Phi-3-mini base model。
執行環境：NeMo container（transformers 版本與訓練時相同，避免 RoPE 相容性問題）
執行：見 run_container.ps1 或直接用下列指令：
  docker run --rm --gpus all -v E:/claude/nvidia-medical-stack:/workspace/data \
    -v E:/claude/hf_cache:/root/.cache/huggingface \
    -v <script_dir>:/workspace/scripts \
    -e HF_HOME=/root/.cache/huggingface \
    nvcr.io/nvidia/nemo:25.02 python /workspace/scripts/merge_lora.py

注意：monai env 的 transformers 5.x 與 Phi-3-mini custom modeling_phi3.py 有 RoPE 相容性問題，
      必須在 NeMo container（transformers 4.x）內執行。
"""
# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.

import os
import logging
from pathlib import Path

import yaml

os.environ.setdefault("HF_HOME", "E:/claude/hf_cache")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)

_script_dir  = Path(__file__).parent
_project_dir = _script_dir.parents[3]   # nvidia-medical-stack/

_container_cfg = _script_dir / "config_container.yaml"
_local_cfg     = _script_dir / "config.yaml"
CFG_PATH = _container_cfg if (_container_cfg).exists() else _local_cfg
with open(CFG_PATH) as f:
    cfg = yaml.safe_load(f)

_ckpt_rel    = cfg["checkpoint"]["dir"].removeprefix("/workspace/data/")
ADAPTER_PATH = _project_dir / _ckpt_rel / "best"
MERGED_PATH  = _project_dir / _ckpt_rel / "merged"


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    model_name = cfg["model"]["name"]
    log.info(f"Base model : {model_name}")
    log.info(f"Adapter    : {ADAPTER_PATH}")
    log.info(f"Output     : {MERGED_PATH}")

    # CPU merge — 3.8B model ~7 GB RAM，48GB 機器綽綽有餘
    log.info("Loading base model (CPU)...")
    base = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
    )

    log.info("Loading LoRA adapter...")
    model = PeftModel.from_pretrained(base, str(ADAPTER_PATH))

    log.info("Merging LoRA weights into base model...")
    model = model.merge_and_unload()

    log.info("Saving merged model...")
    MERGED_PATH.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(MERGED_PATH), safe_serialization=True)

    tokenizer = AutoTokenizer.from_pretrained(str(ADAPTER_PATH), trust_remote_code=True)
    tokenizer.save_pretrained(str(MERGED_PATH))

    size_gb = sum(p.stat().st_size for p in MERGED_PATH.rglob("*") if p.is_file()) / 1024**3
    log.info(f"Done. Merged model: {size_gb:.1f} GB  →  {MERGED_PATH}")


if __name__ == "__main__":
    main()
