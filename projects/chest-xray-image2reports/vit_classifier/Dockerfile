# Phase 7-b ViT 訓練專用 image
# Base: nvidia/cuda:12.6.0-base-ubuntu22.04（本機已有）
# 分層建構方便快取：系統套件 → PyTorch → MONAI + 訓練相依

FROM nvidia/cuda:12.6.0-base-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

# 系統套件：Python 3.10 + pip
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-dev \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3 /usr/bin/python

# PyTorch 2.6.0（cu126，與 conda monai env 版本一致）
RUN pip3 install --no-cache-dir \
    torch==2.6.0 \
    --index-url https://download.pytorch.org/whl/cu126

# MONAI 1.5.2 + 訓練相依套件
RUN pip3 install --no-cache-dir \
    "monai[skimage]==1.5.2" \
    einops \
    mlflow \
    pandas \
    scikit-learn \
    transformers \
    PyYAML

# TensorRT（CUDA 12 相容版）
# tensorrt-cu12 確保裝 CUDA 12 variant（避免 tensorrt_cu13 與 CUDA 12.6 base 不相容）
RUN pip3 install --no-cache-dir \
    tensorrt-cu12 \
    --extra-index-url https://pypi.nvidia.com

# ONNX（torch.onnx.export 必要相依）
RUN pip3 install --no-cache-dir onnx

WORKDIR /workspace
