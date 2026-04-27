#!/bin/bash
# Phase 4 v2 — Run NeMo LoRA fine-tuning inside official NeMo container
#
# Prerequisites:
#   docker pull nvcr.io/nvidia/nemo:25.02
#   docker volume create nemo-checkpoints
#   (Copy hf_import into volume once, see README)
#
# Usage (from PowerShell):
#   docker run ... (see docker_run.ps1)
# Usage (from Git Bash — MSYS_NO_PATHCONV required):
#   bash run_container.sh

SCRIPT_DIR="E:/claude/nvidia-medical-stack/projects/chest-xray-report/llm/v2_nemo"
DATA_ROOT="E:/claude/nvidia-medical-stack"
HF_CACHE="E:/claude/hf_cache"

MSYS_NO_PATHCONV=1 docker run --rm --gpus all \
  -v "${DATA_ROOT}:/workspace/data" \
  -v "${HF_CACHE}:/root/.cache/huggingface" \
  -v "${SCRIPT_DIR}:/workspace/scripts" \
  -e HF_HOME=/root/.cache/huggingface \
  -e TOKENIZERS_PARALLELISM=false \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --shm-size=8g \
  nvcr.io/nvidia/nemo:25.02 \
  python /workspace/scripts/finetune_nemo.py
