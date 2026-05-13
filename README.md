# NVIDIA Medical AI Portfolio

End-to-end medical AI system built on the NVIDIA healthcare stack —
from CT organ segmentation to chest X-ray report generation,
with production deployment and federated learning validation.

> Built with [Claude Code](https://claude.ai/code) as AI pair programmer.
> Hardware: RTX 3060 12 GB (SM 8.6, Ampere) · CUDA 12.6 · TensorRT 10.14.1

---

## The Story

Deploying medical AI in a hospital requires answering four engineering questions:

| # | Question | What we tested |
|---|----------|----------------|
| 1 | Can we train accurate medical models on NVIDIA hardware? | CT organ segmentation + chest X-ray multi-label classification |
| 2 | Is inference fast enough for clinical throughput? | TensorRT FP16/INT8 optimization on both imaging and LLM |
| 3 | Which serving architecture fits which clinical scenario? | Triton (multi-workstation) vs Holoscan (bedside/edge streaming) |
| 4 | Can hospitals learn together without sharing patient data? | NVFLARE federated learning on CT; hardware limit identified for multimodal |

---

## Chapter 1 — CT Organ Segmentation

**Question**: Can MONAI train a production-ready segmentation model, and can TensorRT + Triton serve it?

**Dataset**: [MSD Task03 Liver](http://medicaldecathlon.com/) · SegResNet (18.8 M params)

### Training (Phase 1)

| Metric | Result |
|--------|--------|
| Mean Dice | **0.7382** |
| Liver Dice | 0.9313 |
| Tumor Dice | 0.5450 |

### TensorRT Optimization (Phase 2a)

*patch 96×96×96, RTX 3060*

| Precision | GPU Compute | Speedup | Dice |
|-----------|------------|---------|------|
| FP32 | 67.1 ms | 1.0× | 0.9652 |
| **FP16** | **24.1 ms** | **2.8×** | 0.9653 |
| INT8 | 29.0 ms | 2.3× | 0.9586 |

> FP16 outperforms INT8 on Ampere — mature Tensor Core kernels vs INT8 GroupNorm fallback.
> See [triton_benchmark_analysis.md](docs/triton_benchmark_analysis.md).

### Triton Serving — 5 Backends (Phase 2b)

*gRPC end-to-end, Docker WSL2, patch 96×96×96*

| Backend | Triton gRPC | vs CPU |
|---------|------------|--------|
| PyTorch TorchScript | 247 ms | 9.8× |
| ONNX Runtime | 220 ms | 11.0× |
| TRT FP32 | 234 ms | 10.4× |
| TRT FP16 | 191 ms | 12.7× |
| TRT INT8 | 187 ms | **13.0×** |

*CPU baseline: PyTorch FP32 CPU = 2428 ms. 12.8 MB tensor serialization dominates gRPC overhead.*

---

## Chapter 2 — Chest X-ray → Radiology Report

**Question**: How do we build an end-to-end image-to-text medical AI pipeline, and how much can TensorRT accelerate each stage?

**Dataset**: [OpenI](https://openi.nlm.nih.gov/) · 3,955 frontal chest X-rays · 14-class multi-label · Phi-3-mini LoRA

### Pipeline Overview

```
Chest X-ray (PNG)
    │
    ▼
MONAI ViT-Small          14-label classification + attention heatmap
    │  TensorRT FP16/INT8
    ▼
Structured Prompt        [FINDINGS] risk levels + [KEY REGIONS] anatomy
    │
    ▼
Phi-3-mini LoRA          Free-text radiology report
       TRT-LLM bf16
```

### Stage 1 — ViT-Small Classification (Phase 3)

*batch=1, n=200, RTX 3060*

| Backend | avg_ms | FPS | Speedup |
|---------|--------|-----|---------|
| PyTorch baseline | 26.46 | 37.8 | 1.00× |
| TensorRT FP16 | 2.73 | 366 | **9.34×** |
| TensorRT INT8 | 2.44 | 410 | **9.81×** |

ViT-Small (hidden=384, 12 layers) produces native attention maps — no GradCAM hook needed.
Best val AUC: 0.6106 (from-scratch training on small OpenI dataset).

### Stage 2 — Phi-3-mini Report Generation (Phase 4)

*LoRA fine-tuned (HF PEFT), merged, TRT-LLM bf16 engine, n=20 test prompts*

| Backend | avg_ms | tok/s | Speedup |
|---------|--------|-------|---------|
| HuggingFace baseline | 5,123 | 8.3 | 1.00× |
| TRT-LLM bf16 | 1,349 | 29.1 | **3.80×** |

### End-to-End Pipeline — 5 Combinations (Phase 5)

| Combo | ViT | LLM | Total | Speedup |
|-------|-----|-----|-------|---------|
| A — all baseline | PyTorch 26 ms | HF 5,123 ms | 5,150 ms | 1.00× |
| B | Triton FP16 14 ms | HF 5,123 ms | 5,137 ms | 1.00× |
| C | Triton INT8 13 ms | HF 5,123 ms | 5,136 ms | 1.00× |
| D | Triton FP16 14 ms | TRT-LLM 1,349 ms | 1,363 ms | **3.78×** |
| **E — best** | **Triton INT8 13 ms** | **TRT-LLM 1,349 ms** | **1,362 ms** | **3.78×** |

**Key insight**: LLM optimization (TRT-LLM) drives ~99% of end-to-end speedup.
ViT is already so fast that switching ViT backends contributes < 1 ms to total latency.

---

## Chapter 3 — Deployment Architecture

**Question**: Same TRT engine — Triton or Holoscan? The answer depends on the clinical scenario.

### The Trade-off

| | Triton Inference Server | Holoscan SDK |
|---|---|---|
| Design metaphor | AI microservice | Sensor stream processor |
| Communication | HTTP / gRPC (request-response) | GXF message bus (in-memory) |
| Concurrency | Dynamic batching — many clients | Single continuous stream |
| Target deployment | Cloud / PACS server | Edge device (IGX Orin, bedside) |
| Best fit | 10 workstations uploading to one server | OR camera at 30 fps, real-time overlay |

### Benchmark — Same TRT Engine, Two Architectures (Phase 5)

*RTX 3060, batch=1, n=100+10 warmup, Holoscan SDK 4.2.0*

| Backend | avg_ms | p95_ms | TRT_FPS |
|---------|--------|--------|---------|
| Holoscan FP16 | 2.46 | 3.30 | **407** |
| Holoscan INT8 | 2.96 | 7.54 | **337** |
| Triton FP16 | 5.44 | 10.46 | **184** |
| Triton INT8 | 5.00 | 9.95 | **200** |

Holoscan ~2× faster — the gap is architectural (GXF in-memory vs HTTP serialization),
not computational. Both run the identical `vit_small_fp16.engine`.

See [holoscan/README.md](projects/chest-xray-image2reports/holoscan/README.md) for pipeline details and operator DAG.

---

## Chapter 4 — Privacy-Preserving Learning

**Question**: Can hospitals train a shared model without sharing patient data?

### CT Segmentation FL — Completed (Phase 2c)

*NVFLARE 2.7.2 · kind cluster · 3-site simulation · single RTX 3060*

| Strategy | Config | Final Mean Dice | Gap vs Centralized |
|----------|--------|----------------|--------------------|
| Strategy A | 5 ep × 20 rounds | 0.4115 | −0.3267 |
| **Strategy B** | **1 ep × 100 rounds** | **0.4472** | **−0.2910** |
| Centralized | — | 0.7382 | baseline |

Strategy B wins: more frequent aggregation reduces client drift on heterogeneous data splits.

![FL Comparison](projects/fl-kind/results/fl_ab_comparison.png)

### Multimodal FL — Hardware Limit Identified

Attempted to extend FL to the full image-to-text pipeline (ViT + Phi-3).
Finding: a single RTX 3060 (12 GB) cannot simultaneously load both models across 3 FL sites.
Production deployment would require multi-GPU nodes or model sharding across devices.

---

## Repository Structure

```
nvidia-medical-stack/
├── projects/
│   ├── ct-segmentation/
│   │   ├── training/           # SegResNet train.py + config_run3.yaml
│   │   ├── export/             # ONNX / TRT / TorchScript export + benchmark
│   │   └── inference/          # Triton docker-compose.yml + triton_client.py
│   ├── fl-kind/
│   │   ├── scripts/            # FL pipeline + Strategy A/B comparison
│   │   └── results/            # fl_ab_comparison.png
│   └── chest-xray-image2reports/
│       ├── vit_classifier/     # MONAI ViT-Small train + TRT export + benchmark
│       ├── llm/                # Phi-3 LoRA finetune + TRT-LLM build + benchmark
│       ├── triton/             # Triton model repo (vit_fp16, vit_int8) + pipeline benchmark
│       ├── holoscan/           # Holoscan SDK pipeline + Holoscan vs Triton benchmark
│       └── demo/               # Sample X-ray + generated report
├── models/
│   ├── exported/
│   │   ├── chest-xray-vit/     # vit_small.onnx, vit_small_fp16/int8.engine
│   │   └── chest-xray-classifier/  # DenseNet baseline
│   └── triton/                 # CT-seg Triton model repository (5 backends)
├── data/
│   ├── openi/processed/        # OpenI JSONL + labels + splits
│   ├── splits/                 # CT train/val/test + FL 3-site splits
│   └── experiments/            # Benchmark JSON + PNG results
├── experiments/
│   ├── ct-seg/                 # MLflow runs (CT segmentation)
│   └── chest-xray-vit-llm/    # Benchmark results (ViT + LLM + Triton + Holoscan)
└── docs/
    ├── triton_benchmark_analysis.md
    ├── kind_deployment.md
    └── project_story.md
```

---

## NVIDIA Tools Used

| Tool | Role in this project |
|------|---------------------|
| **MONAI** | Medical imaging training — SegResNet (CT), ViT-Small (chest X-ray) |
| **TensorRT 10** | FP16/INT8 engine optimization, Ampere Tensor Core acceleration |
| **Triton Inference Server** | Multi-backend serving (PyTorch / ONNX / TRT) via HTTP/gRPC |
| **Holoscan SDK 4.2.0** | GXF streaming pipeline — operator DAG, edge AI (IGX Orin target) |
| **TRT-LLM 0.17** | LLM inference engine — Phi-3-mini bf16, 3.80× vs HuggingFace |
| **NeMo (PEFT fallback)** | LoRA fine-tuning framework (MegatronStrategy unavailable on WSL2) |
| **NVFLARE 2.7.2** | Federated learning — FedAvg (ScatterAndGather), kind k8s simulation |

---

## Key Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Image encoder | ViT-Small over DenseNet-121 | Native attention maps (no GradCAM); Transformer architecture benefits more from TRT (9× vs 3×) |
| LLM | Phi-3-mini 3.8B | Fits in 12 GB VRAM alongside ViT; strong instruction-following for structured medical prompts |
| Serving (cloud) | Triton | Dynamic batching for concurrent PACS workstations; multi-backend A/B testing |
| Serving (edge) | Holoscan | In-memory GXF operator DAG; natural fit for continuous sensor streams and IGX Orin |
| FL strategy | 1 ep × N rounds over 5 ep × fewer | More frequent aggregation reduces client drift on heterogeneous splits |
| FL scope | CT only (not multimodal) | Single RTX 3060 cannot run ViT + LLM simultaneously across 3 FL sites |

---

## Environment

```
OS       : Windows 11 + WSL2 (Ubuntu 22.04)
GPU      : NVIDIA GeForce RTX 3060 12 GB (SM 8.6, Ampere)
Driver   : 595.97  |  CUDA : 12.6
PyTorch  : 2.5.1+cu126
MONAI    : 1.5.2
TensorRT : 10.14.1.48 (WSL2) / 10.8.0 (Triton 25.01 container)
NVFLARE  : 2.7.2
Triton   : 25.01-py3
Holoscan : 4.2.0
TRT-LLM  : 0.17
```

---

## Author

AI Team Lead · Taipei City Hospital · Statistics PhD (NYCU)
10 SCI publications · 3 patents · Targeting NVIDIA Solutions Architect (Healthcare)

*Developed with [Claude Code](https://claude.ai/code) (claude-sonnet-4-6) —
AI pair programmer for architecture decisions, code generation, and documentation.*
