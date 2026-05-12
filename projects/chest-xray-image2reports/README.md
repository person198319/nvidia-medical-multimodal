# Chest X-ray Image-to-Report

Automated radiology report generation from chest X-ray images using a
two-stage pipeline: **MONAI ViT-Small** for image understanding and
**Phi-3-mini LoRA** for free-text report generation.

Demonstrates the full NVIDIA toolchain end-to-end:
**MONAI → TensorRT → NeMo (PEFT) → TRT-LLM → Triton Inference Server → Holoscan**

> Hardware: NVIDIA GeForce RTX 3060 12 GB · Dataset: OpenI (~3,955 chest X-rays)

---

## Architecture

```
Chest X-ray (224×224)
       │
       ▼
┌─────────────────────────┐
│  MONAI ViT-Small        │  14-class multi-label classifier
│  (save_attn=True)       │  Native attention maps — no GradCAM needed
│  → TensorRT FP16/INT8   │  9.34× / 9.81× speedup vs PyTorch
└────────────┬────────────┘
             │  risk probabilities (14 labels)
             │  attention heatmap  (14×14 → anatomical regions)
             ▼
     Structured Prompt
     ┌──────────────────────────────────────────┐
     │ [FINDINGS]                               │
     │ High risk (>=0.50): Cardiomegaly (0.51)… │
     │ [KEY REGIONS]                            │
     │ left upper zone (high), cardiac (high)…  │
     └──────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────┐
│  Phi-3-mini-4k-instruct │  LoRA fine-tuned on OpenI reports
│  HF PEFT (LoRA r=16)    │  3 epochs · eval_loss 0.9578
│  → TRT-LLM bf16         │  3.80× speedup vs HuggingFace
└────────────┬────────────┘
             │
             ▼
   Radiology Report (free text)

Both models served independently via Triton Inference Server (HTTP/gRPC)

Alternative deployment: Holoscan SDK streaming pipeline (Step 7)
— same TRT engine, GXF operator DAG, ~2× faster than Triton HTTP (in-memory bus)
```

---

## Performance

### ViT-Small (image encoder) — RTX 3060, batch=1, n=200

| Backend | Latency | FPS | Speedup |
|---------|--------:|----:|--------:|
| PyTorch baseline | 26.46 ms | 37.8 | 1.00× |
| TensorRT FP16 | 2.73 ms | 366 | **9.34×** |
| TensorRT INT8 | 2.44 ms | 410 | **9.81×** |

### Phi-3-mini LoRA (report generator) — n=20 test prompts

| Backend | avg latency | tok/s | Speedup |
|---------|------------:|------:|--------:|
| HuggingFace baseline | 5,123 ms | 8.3 | 1.00× |
| TRT-LLM bf16 | 1,349 ms | 29.1 | **3.80×** |

### Holoscan vs Triton — ViT-Small streaming inference (Step 7, batch=1, n=100)

| Backend | avg_ms | p95_ms | TRT_FPS | Architecture |
|---------|--------|--------|---------|-------------|
| Holoscan FP16 | 2.46 | 3.30 | **407** | GXF in-memory pipeline |
| Holoscan INT8 | 2.96 | 7.54 | **337** | GXF in-memory pipeline |
| Triton FP16 | 5.44 | 10.46 | **184** | HTTP request/response |
| Triton INT8 | 5.00 | 9.95 | **200** | HTTP request/response |

> Holoscan ~2× faster: same TRT engine, gap is HTTP serialization overhead not GPU compute.
> Triton wins for concurrent multi-client (dynamic batching); Holoscan wins for single-stream edge AI.

### End-to-end pipeline (5 combinations)

| Combo | ViT | LLM | Total | Speedup |
|-------|-----|-----|------:|--------:|
| A | PyTorch 26.46 ms | HF 5,123 ms | 5,150 ms | 1.00× |
| B | Triton FP16 13.77 ms | HF 5,123 ms | 5,137 ms | 1.00× |
| C | Triton INT8 13.08 ms | HF 5,123 ms | 5,136 ms | 1.00× |
| D | Triton FP16 13.77 ms | TRT-LLM 1,349 ms | 1,363 ms | **3.78×** |
| E | Triton INT8 13.08 ms | TRT-LLM 1,349 ms | 1,362 ms | **3.78×** |

> Key insight: TRT-LLM contributes ~99% of end-to-end speedup.
> ViT optimization dominates per-image FPS but is negligible in a
> report-generation pipeline dominated by token generation latency.

---

## Demo

See [`demo/sample_report.md`](demo/sample_report.md) for example pipeline
inputs and outputs on OpenI test cases.

---

## Project Structure

```
chest-xray-image2reports/
├── vit_classifier/          # MONAI ViT-Small training & export
│   ├── train.py             # Step 1: fine-tune ViT on OpenI 14-label
│   ├── export_trt.py        # Step 2: ONNX → TRT FP16/INT8
│   ├── benchmark_all.py     # Step 2: PyTorch vs TRT latency
│   ├── model.py             # ViT-Small definition (save_attn=True)
│   ├── dataset.py           # ChestXrayDataset (OpenI)
│   ├── config.yaml          # Hyperparameters
│   └── Dockerfile           # phase7b-vit container (TRT 10.15)
│
├── llm/                     # Phi-3 LoRA fine-tuning & TRT-LLM
│   ├── prepare_llm_data.py  # Step 3: ViT inference → JSONL
│   ├── finetune_phi3.py     # Step 4: LoRA training (HF PEFT)
│   ├── merge_lora.py        # Step 5a: merge adapter → full model
│   ├── build_trtllm.py      # Step 5b: build TRT-LLM engine
│   ├── benchmark_llm.py     # Step 5c: HF vs TRT-LLM benchmark
│   └── config.yaml          # LoRA / training config
│
├── triton/                  # Triton Inference Server deployment
│   ├── triton_models/       # model.plan + config.pbtxt (vit_fp16, vit_int8)
│   ├── run_triton.ps1       # Start tritonserver:25.01-py3
│   ├── bench_vit_triton.py  # Triton HTTP latency benchmark
│   └── benchmark_pipeline.py # 5-combo end-to-end comparison
│
├── holoscan/                # Holoscan SDK streaming inference pipeline (Step 7)
│   ├── pipeline.py          # ChestXrayHoloscanApp — GXF operator DAG
│   ├── benchmark.py         # Holoscan vs Triton comparison
│   ├── operators/           # ImageSourceOp, PreprocessorOp, TRTInferenceOp, ReporterOp
│   ├── rebuild_engines.py   # Rebuild TRT engines for current TRT version
│   └── run.sh               # WSL2 launcher (LD_LIBRARY_PATH + ulimit)
│
├── demo/                    # Sample inputs and generated outputs
│   ├── sample_cxr1000.png   # OpenI chest X-ray (public domain)
│   └── sample_report.md     # Pipeline input → output walkthrough
│
└── EXPERIMENT_LOG.md        # Full experiment log with pitfalls & solutions
```

---

## Quick Start

### Prerequisites
- Docker Desktop with GPU support
- NVIDIA driver ≥ 525, CUDA 12.x
- ~15 GB free VRAM + storage for model weights

### Step 1 — Train ViT

```bash
docker build -f vit_classifier/Dockerfile -t phase7b-vit .
docker run --gpus all --rm \
  -v /path/to/data:/workspace/data \
  -v /path/to/models:/workspace/models \
  phase7b-vit python vit_classifier/train.py
```

### Step 2 — Export to TensorRT

```bash
docker run --gpus all --rm \
  -v /path/to/models:/workspace/models \
  phase7b-vit python vit_classifier/export_trt.py
```

### Step 3–5 — LLM Data Prep, Fine-tune, Build TRT-LLM

```bash
# Run inside the phase7b-vit container (has MONAI + PyTorch)
python llm/prepare_llm_data.py
python llm/finetune_phi3.py
python llm/merge_lora.py

# TRT-LLM build requires tensorrt-llm container
python llm/build_trtllm.py
```

### Step 6 — Triton Deployment

```powershell
# Windows
.\triton\run_triton.ps1
python triton/bench_vit_triton.py
python triton/benchmark_pipeline.py
```

### Step 7 — Holoscan Streaming Pipeline (WSL2)

```bash
# WSL2 — same TRT engines, GXF operator DAG
ulimit -s 32768
export LD_LIBRARY_PATH=/home/$USER/.local/lib/python3.10/site-packages/nvidia/cuda_runtime/lib
export WORKSPACE_ROOT=/mnt/e/claude/nvidia-medical-stack
cd projects/chest-xray-image2reports/holoscan

# FP16 / INT8 streaming benchmark
bash run.sh pipeline.py --precision fp16 --n-images 100
bash run.sh pipeline.py --precision int8 --n-images 100

# Holoscan vs Triton comparison chart
bash run.sh benchmark.py --n-images 100
```

---

## Training Results

| Component | Result |
|-----------|--------|
| ViT-Small val AUC | 0.6106 (14-label, OpenI ~3,955 images, trained from scratch) |
| Phi-3 LoRA train loss | 0.8864 |
| Phi-3 LoRA eval loss | 0.9578 |
| LoRA config | r=16, α=32, targets: o_proj / qkv_proj / gate_up_proj / down_proj |

---

## Key Engineering Notes

See [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md) for full details. Notable issues:

- **Windows WDDM `cuMemGetInfo` bug**: reports only 0.03 GiB free VRAM on RTX 3060
  after loading a 7.3 GB TRT-LLM engine. Fix: `KvCacheConfig(max_tokens=512)`.
- **TRT serialization version mismatch**: phase7b-vit container (TRT 10.15, v240)
  incompatible with tritonserver:25.01 (TRT 10.8, v239). Fix: rebuild engines
  with `trtexec` inside the target Triton container.
- **W8A16 quantization**: requires pre-calibrated `per_channel_scale` via
  `nvidia-modelopt`; not supported directly via TRT-LLM high-level API.

---

## Dataset

[OpenI — Indiana University Chest X-ray Collection](https://openi.nlm.nih.gov/)
(public domain). 3,955 frontal chest X-rays with free-text radiology reports.
14-class labels derived from report text using CheXpert labeler conventions.

Split: train 2,187 / val 300 / test 415 (LLM fine-tuning)
