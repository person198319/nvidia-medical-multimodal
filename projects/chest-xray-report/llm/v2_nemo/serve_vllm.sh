#!/usr/bin/env bash
# Phase 5 — vLLM serving: Phi-3-mini-4k-instruct + chest-xray LoRA (merged)
# 執行環境：WSL2 bash 或 Git Bash（加 MSYS_NO_PATHCONV=1）
#
# 前置：
#   1. Docker Desktop 已啟動
#   2. merge_lora.py 已完成（merged/ 目錄存在）
#
# API 端點（啟動後）：
#   POST http://localhost:8000/v1/chat/completions
#   GET  http://localhost:8000/v1/models

set -euo pipefail

MERGED_PATH="E:/claude/nvidia-medical-stack/models/checkpoints/chest-xray-llm-nemo/merged"
MODEL_CONTAINER_PATH="/model"
VLLM_IMAGE="vllm/vllm-openai:latest"
CONTAINER_NAME="chest-xray-llm-v2-serve"
PORT=8000

# 若已有舊 container 先移除
if docker ps -a --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
    echo "Removing existing container: ${CONTAINER_NAME}"
    docker rm -f "${CONTAINER_NAME}"
fi

echo "Starting vLLM serving container..."
echo "  Model : ${MERGED_PATH}"
echo "  Port  : ${PORT}"

MSYS_NO_PATHCONV=1 docker run \
    --name "${CONTAINER_NAME}" \
    --gpus all \
    --shm-size 8g \
    -p "${PORT}:8000" \
    -v "${MERGED_PATH}:${MODEL_CONTAINER_PATH}:ro" \
    -v "E:/claude/hf_cache:/root/.cache/huggingface" \
    "${VLLM_IMAGE}" \
        --model "${MODEL_CONTAINER_PATH}" \
        --dtype bfloat16 \
        --max-model-len 4096 \
        --max-num-seqs 4 \
        --served-model-name "chest-xray-phi3"

# --dtype bfloat16         : Phi-3 預訓練格式，避免 fp16 精度損失
# --max-model-len 4096     : Phi-3-mini 支援 4k context
# --max-num-seqs 4         : RTX 3060 12GB，限制並發
# --served-model-name      : API 呼叫時的 model 欄位值
