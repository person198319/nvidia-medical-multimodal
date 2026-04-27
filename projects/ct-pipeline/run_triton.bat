@echo off
REM ===========================================================================
REM  Triton Inference Server 啟動腳本
REM  模型：SegResNet CT 分割（ONNX + TRT FP16）
REM  需求：Docker Desktop 運行中 + nvcr.io/nvidia/tritonserver:24.11-py3 已拉取
REM ===========================================================================

SET MODEL_REPO=E:\claude\nvidia-medical-stack\triton_models
SET IMAGE=nvcr.io/nvidia/tritonserver:24.11-py3
SET CONTAINER=triton_ct_seg

REM 停止已有的 triton 容器
docker stop %CONTAINER% 2>NUL
docker rm %CONTAINER% 2>NUL

echo [Triton] Starting server with model repository: %MODEL_REPO%
echo [Triton] Image: %IMAGE%

docker run -d ^
  --name %CONTAINER% ^
  --gpus all ^
  -p 8000:8000 ^
  -p 8001:8001 ^
  -p 8002:8002 ^
  -v %MODEL_REPO%:/models ^
  %IMAGE% ^
  tritonserver --model-repository=/models ^
    --log-verbose=1 ^
    --backend-config=tensorrt,plugins=

echo.
echo [Triton] Waiting for server to be ready...
timeout /t 10 /nobreak > NUL

REM Check health
curl -s http://localhost:8000/v2/health/ready && (
  echo [Triton] Server ready!
  echo [Triton] HTTP: http://localhost:8000
  echo [Triton] gRPC: localhost:8001
  echo [Triton] Metrics: http://localhost:8002/metrics
) || (
  echo [Triton] Server not ready yet. Check: docker logs %CONTAINER%
)
