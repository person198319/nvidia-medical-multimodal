# Phase 7-b Step 6 — 啟動 Triton Inference Server（ViT FP16 + INT8）
# Usage: .\run_triton.ps1

$DATA_ROOT   = "E:/claude/nvidia-medical-stack"
$TRITON_REPO = "E:/claude/nvidia-medical-stack/projects/chest-xray-image2reports/triton/triton_models"

Write-Host "Starting Triton Inference Server..."
Write-Host "Model repo: $TRITON_REPO"

docker run --rm --gpus all `
  --name triton-phase7b `
  -p 8000:8000 `
  -p 8001:8001 `
  -p 8002:8002 `
  -v "${TRITON_REPO}:/models" `
  -v "${DATA_ROOT}:/workspace/data" `
  nvcr.io/nvidia/tritonserver:25.01-py3 `
  tritonserver --model-repository=/models --log-verbose=0
