# Phase 4 v2 — Run NeMo LoRA fine-tuning (PowerShell, recommended on Windows)
# Usage: .\run_container.ps1

$DATA_ROOT = "E:/claude/nvidia-medical-stack"
$HF_CACHE  = "E:/claude/hf_cache"
$SCRIPT_DIR = "E:/claude/nvidia-medical-stack/projects/chest-xray-report/llm/v2_nemo"

docker run --rm --gpus all `
  -v "${DATA_ROOT}:/workspace/data" `
  -v "${HF_CACHE}:/root/.cache/huggingface" `
  -v "${SCRIPT_DIR}:/workspace/scripts" `
  -e HF_HOME=/root/.cache/huggingface `
  -e TOKENIZERS_PARALLELISM=false `
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True `
  -e CUDA_VISIBLE_DEVICES=0 `
  --shm-size=8g `
  nvcr.io/nvidia/nemo:25.02 `
  python /workspace/scripts/finetune_nemo.py
