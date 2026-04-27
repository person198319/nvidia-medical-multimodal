#!/usr/bin/env bash
# 用途：以 vLLM Docker container 提供 OpenAI 相容 API
# 執行環境：WSL2 bash
# 前置：
#   1. Docker Desktop 已啟動
#   2. quantize_awq.py 已完成（awq_int4/ 目錄存在）
#
# API 端點（啟動後）：
#   POST http://localhost:8000/v1/chat/completions
#   GET  http://localhost:8000/v1/models

set -euo pipefail

MODEL_HOST_PATH="/e/claude/nvidia-medical-stack/models/checkpoints/chest-xray-llm/merged"
MODEL_CONTAINER_PATH="/model"
VLLM_IMAGE="vllm/vllm-openai:latest"
CONTAINER_NAME="chest-xray-llm-serve"
PORT=8000

# 若已有舊 container 先移除
if docker ps -a --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
    echo "Removing existing container: ${CONTAINER_NAME}"
    docker rm -f "${CONTAINER_NAME}"
fi

echo "Starting vLLM serving container..."
echo "  Model : ${MODEL_HOST_PATH}"
echo "  Port  : ${PORT}"

docker run \
    --name "${CONTAINER_NAME}" \
    --gpus all \
    --shm-size 8g \
    -p "${PORT}:8000" \
    -v "${MODEL_HOST_PATH}:${MODEL_CONTAINER_PATH}:ro" \
    "${VLLM_IMAGE}" \
        --model "${MODEL_CONTAINER_PATH}" \
        --quantization bitsandbytes \
        --load-format bitsandbytes \
        --dtype half \
        --max-model-len 1024 \
        --max-num-seqs 4 \
        --served-model-name "chest-xray-llm"

# --quantization bitsandbytes  : vLLM 容器內動態 4-bit 量化，無需預量化
# --load-format bitsandbytes   : 與上面搭配使用
# --max-model-len 1024         : 超出訓練時 768，保留推論彈性
# --max-num-seqs 4             : RTX 3060 12GB，限制並發數量
# --served-model-name          : API 呼叫時的 model 欄位值
