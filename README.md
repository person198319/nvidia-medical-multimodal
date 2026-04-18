# NVIDIA Medical AI Portfolio

End-to-end medical AI pipeline built on the NVIDIA healthcare ecosystem —
from CT image segmentation to production inference serving and federated learning simulation.

> Built with [Claude Code](https://claude.ai/code) (Anthropic) as an AI pair programmer.

---

## Overview

| Phase | Topic | Tools | Status |
|-------|-------|-------|--------|
| 1 | CT Organ Segmentation (Centralized) | MONAI · PyTorch · SegResNet | ✅ |
| 2a | Inference Optimization | TensorRT 10.7 FP32/FP16/INT8 · ONNX | ✅ |
| 2b | Inference Serving | Triton Inference Server 25.01 · Docker | ✅ |
| 2c | Federated Learning Simulation | NVFLARE 2.7.2 · Kubernetes (kind) | ✅ |

**Hardware**: NVIDIA GeForce RTX 3060 12 GB (SM 8.6, Ampere) · CUDA 12.6 · TensorRT 10.7.0

---

## Key Results

### Phase 1 — Centralized Training (MONAI + SegResNet)

Dataset: [MSD Task03 Liver](http://medicaldecathlon.com/) · Model: SegResNet init_filters=32 (18.8 M params)

| Metric | Best (epoch 79 / 100) |
|--------|----------------------|
| Mean Dice | **0.7382** |
| Liver Dice | 0.9313 |
| Tumor Dice | 0.5450 |

### Phase 2a — TensorRT Optimization

*Measured via `trtexec` inside Triton 25.01 container, patch 96×96×96, RTX 3060*

| Precision | GPU Compute | Speedup vs FP32 | Mean Dice |
|-----------|------------|----------------|-----------|
| FP32 | 67.1 ms | 1.0× | 0.9652 |
| **FP16** | **24.1 ms** | **2.8×** | 0.9653 |
| INT8 | 29.0 ms | 2.3× | 0.9586 |

> FP16 outperforms INT8 on Ampere due to mature Tensor Core kernels and INT8 GroupNorm/SiLU fallback.
> See [triton_benchmark_analysis.md](docs/triton_benchmark_analysis.md).

### Phase 2b — Triton Inference Server (5 Backends)

*gRPC end-to-end latency, Docker WSL2, patch 96×96×96. Includes ~167 ms serialization overhead.*

| Backend | Triton gRPC | vs CPU baseline |
|---------|------------|----------------|
| PyTorch TorchScript | 247 ms | 9.8× |
| ONNX Runtime | 220 ms | 11.0× |
| TRT FP32 | 234 ms | 10.4× |
| TRT FP16 | 191 ms | 12.7× |
| TRT INT8 | 187 ms | 13.0× |

*CPU baseline: PyTorch FP32 CPU = 2428 ms. Network overhead dominates gRPC for 12.8 MB tensors.*

### Phase 2c — Federated Learning (NVFLARE + kind)

*3-site simulation on single RTX 3060, site-1 validation*

| Strategy | Config | Final Mean Dice | Gap vs Centralized |
|----------|--------|----------------|--------------------|
| Strategy A | 5 ep × 20 rounds | 0.4115 | -0.3267 |
| **Strategy B** | **1 ep × 100 rounds** | **0.4472** | **-0.2910** |
| Centralized | — | 0.7382 | baseline |

Strategy B wins: more frequent aggregation reduces client drift on heterogeneous data splits.

![FL Comparison](projects/fl-kind/results/fl_ab_comparison.png)

---

## Repository Structure

```
nvidia-medical-ai/
├── projects/
│   ├── ct-segmentation/
│   │   ├── training/             # MONAI training (train.py, config_run3.yaml, model.py)
│   │   ├── export/               # ONNX · TRT · TorchScript export + Triton benchmark
│   │   ├── inference/            # Triton docker-compose.yml + triton_client.py
│   │   └── notebooks/            # Data exploration
│   └── fl-kind/
│       ├── scripts/              # FL pipeline automation + comparison chart
│       └── results/              # fl_ab_comparison.png
├── models/
│   └── triton/                   # Triton model repository (configs, no large binaries)
│       ├── ct-seg-pytorch/       # TorchScript — PyTorch backend
│       ├── ct-seg-segresnet/     # ONNX — onnxruntime backend
│       ├── ct-seg-trt-fp32/      # TensorRT FP32
│       ├── ct-seg-trt-fp16/      # TensorRT FP16 (recommended)
│       └── ct-seg-trt-int8/      # TensorRT INT8
├── data/splits/                  # Train/val/test & FL 3-site splits (no raw images)
├── experiments/ct-seg/mlruns/    # MLflow tracking
├── docs/
│   ├── kind_deployment.md        # kind vs K8s/K3s/minikube comparison + full setup guide
│   ├── docker_compose_vs_k8s.md  # Architecture decision: when to use which
│   └── triton_benchmark_analysis.md  # gRPC bottleneck analysis + INT8 vs FP16 explanation
├── Dockerfile.train
└── environment.yml
```

---

## NVIDIA Tools

| Tool | Purpose |
|------|---------|
| **MONAI** | Medical imaging training framework — SegResNet, transforms, DiceCELoss |
| **TensorRT 10.7** | FP16/INT8 engine optimization, Ampere Tensor Core acceleration |
| **Triton Inference Server** | Multi-backend serving (PyTorch / ONNX / TRT) via gRPC/HTTP |
| **NVFLARE 2.7.2** | Federated learning — FedAvg (ScatterAndGather), 3-site simulation |
| **CUDA 12.6** | GPU compute foundation |

---

## Quickstart

### Phase 1 — Training

```bash
conda activate monai
python projects/ct-segmentation/training/train.py \
  --config projects/ct-segmentation/training/config_run3.yaml
```

### Phase 2a — TensorRT Export

```bash
# Build TRT engines inside Triton container (ensures platform compatibility)
docker run --rm --gpus all \
  -v $(pwd)/models:/workspace \
  nvcr.io/nvidia/tritonserver:25.01-py3 \
  bash -c "/usr/src/tensorrt/bin/trtexec \
    --onnx=/workspace/exported/ct-seg_segresnet_run3.onnx \
    --saveEngine=/workspace/triton/ct-seg-trt-fp16/1/model.plan --fp16"
```

### Phase 2b — Triton Serving

```bash
cd projects/ct-segmentation/inference
docker compose up -d
curl http://localhost:8000/v2/health/ready
python ../export/triton_benchmark.py --n_runs 30
```

### Phase 2c — Federated Learning

```bash
# Full setup: docs/kind_deployment.md
kind create cluster --name fl-cluster --config k8s/kind-config.yaml
kubectl apply -f k8s/namespace.yaml -f k8s/fl-server.yaml -f k8s/fl-clients.yaml
```

---

## Key Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| FL orchestration | NVFLARE | Native K8s support, ScatterAndGather FedAvg |
| Cluster tool | **kind** over minikube/K3s | Multi-node + NetworkPolicy isolation on single machine |
| Inference deploy | **Docker Compose** for Triton | Single-node; K8s adds complexity without benefit |
| Precision | **FP16** for production | Dice preserved (0.9653), 2.8× speedup, stable on Ampere |
| FL strategy | **1 ep × N rounds** > 5 ep × fewer rounds | More frequent aggregation reduces client drift |

---

## Environment

```
OS       : Windows 11 + WSL2 (Ubuntu 22.04)
GPU      : NVIDIA GeForce RTX 3060 12 GB (SM 8.6, Ampere)
Driver   : 595.97  |  CUDA : 12.6
PyTorch  : 2.5.1+cu126
MONAI    : 1.5.2
TensorRT : 10.7.0
NVFLARE  : 2.7.2
Triton   : 25.01-py3
```

---

## Author

AI Team Lead · Taipei City United Hospital · Statistics PhD (NYCU)
10 SCI publications · 3 patents · Targeting NVIDIA Solutions Architect (Healthcare)

*Developed with [Claude Code](https://claude.ai/code) (claude-sonnet-4-6) —
AI pair programmer for code generation, architecture decisions, and documentation.*
