#!/usr/bin/env bash
# Holoscan WSL2 啟動腳本
# 用途：設定 LD_LIBRARY_PATH 與 stack size，然後執行 pipeline.py 或 benchmark.py
#
# 執行範例：
#   bash run.sh pipeline.py --precision fp16
#   bash run.sh pipeline.py --precision int8
#   bash run.sh benchmark.py --n-images 100

set -e

CUDA_LIB="/home/wschen/.local/lib/python3.10/site-packages/nvidia/cuda_runtime/lib"
WORKSPACE_ROOT="/mnt/e/claude/nvidia-medical-stack"

export LD_LIBRARY_PATH="${CUDA_LIB}:${LD_LIBRARY_PATH}"
export WORKSPACE_ROOT="${WORKSPACE_ROOT}"

# Holoscan 建議 stack size >= 32MB
ulimit -s 32768

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[run.sh] LD_LIBRARY_PATH includes: ${CUDA_LIB}"
echo "[run.sh] WORKSPACE_ROOT: ${WORKSPACE_ROOT}"
echo "[run.sh] Running: python3 ${SCRIPT_DIR}/$*"
echo ""

python3 "${SCRIPT_DIR}/$@"
