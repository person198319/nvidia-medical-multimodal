# Chest X-ray Report — Experiment Results

## Hardware
- GPU: NVIDIA RTX 3060 12GB (SM 8.6, Ampere)
- RAM: 48 GB
- Driver: 595.97 / CUDA 12.6

---

## Phase 2：DenseNet-121 Classifier Training

**Dataset:** OpenI (Indiana University), 14-label multi-label classification
**Framework:** PyTorch + MONAI transforms, AMP training

| Metric | Value |
|--------|-------|
| Best epoch | 6 |
| Val mean AUC | **0.8192** |

### Per-label AUC
| Label | AUC |
|-------|-----|
| Consolidation | 0.9800 |
| Fibrosis | 0.9611 |
| Effusion | 0.9072 |
| Cardiomegaly | 0.8878 |
| Emphysema | 0.8799 |
| Atelectasis | 0.8297 |
| Edema | 0.8139 |
| Pleural Thickening | 0.7667 |
| Mass | 0.7631 |
| Nodule | 0.7272 |
| Infiltration | 0.6918 |
| Pneumonia | 0.6222 |
| Hernia | nan（樣本不足）|
| Pneumothorax | nan（樣本不足）|

**Checkpoint:** `models/checkpoints/chest-xray-classifier/best.pt`

---

## Phase 3：Model Export & Benchmark

### Exported Models
| Format | Path |
|--------|------|
| ONNX | `models/exported/chest-xray-classifier/densenet121.onnx` |
| TRT FP16 | `models/exported/chest-xray-classifier/densenet121_fp16.engine` |
| TRT INT8 | `models/exported/chest-xray-classifier/densenet121_int8.engine` |

### Inference Benchmark（RTX 3060 12GB, n_runs=200, warm-up=20）

#### Batch Size = 1（即時推論）
| Format | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | FPS |
|--------|-----------|----------|----------|----------|-----|
| PyTorch | 40.46 | 40.08 | 52.44 | 61.11 | 24.7 |
| ONNX | 20.10 | 19.04 | 27.99 | 31.49 | 49.8 |
| TRT FP16 | **11.79** | 11.31 | 16.70 | 19.75 | **84.8** |
| TRT INT8 | 12.85 | 12.27 | 19.87 | 22.74 | 77.8 |

#### Batch Size = 4
| Format | Mean (ms) | P95 (ms) | FPS |
|--------|-----------|----------|-----|
| PyTorch | 36.23 | 48.21 | 110.4 |
| ONNX | 20.73 | 29.61 | 192.9 |
| TRT FP16 | **12.22** | 17.69 | **327.4** |
| TRT INT8 | 12.48 | 17.12 | 320.6 |

#### Batch Size = 8（批次推論）
| Format | Mean (ms) | P95 (ms) | FPS |
|--------|-----------|----------|-----|
| PyTorch | 32.41 | 44.44 | 246.8 |
| ONNX | 23.39 | 26.66 | 342.0 |
| TRT FP16 | **11.78** | 15.51 | **679.1** |
| TRT INT8 | 12.33 | 16.45 | 648.7 |

### Key Findings
- **TRT FP16 最佳**：BS=1 時 3.4x 加速 vs PyTorch，延遲穩定在 ~12ms
- **TRT INT8 無優勢**：RTX 3060 INT8 tensor core 效益有限，與 FP16 相近
- **ONNX 中間值**：2x 加速，無需 TensorRT 環境即可部署
- TRT FP16 延遲幾乎不隨 batch size 增加（12ms BS=1 vs 11.78ms BS=8）

**Result files:** `experiments/chest-xray-classifier/benchmark_bs{1,4,8}.{json,png}`

---

## Phase 4-5：Phi-3.5-mini LoRA Fine-tuning

**Base model:** microsoft/Phi-3.5-mini-instruct
**Framework:** HuggingFace PEFT
**LoRA config:** r=16, alpha=32, dropout=0.05
**Target modules:** qkv_proj, gate_up_proj, o_proj, down_proj
**Training data:** OpenI radiology reports（原文）

| Item | Path |
|------|------|
| Best LoRA adapter | `models/checkpoints/chest-xray-llm/best/` |
| Epoch 3 adapter | `models/checkpoints/chest-xray-llm/epoch03/` |
| Merged model | `models/checkpoints/chest-xray-llm/merged/` |

---

## Phase 6：Triton Inference Server（Classifier）

**Model repo:** `projects/chest-xray-report/chest-xray-classifier/`
- Backend: TensorRT（FP16 engine）
- Input: `[batch, 3, 224, 224]` NCHW FP32
- Output: `[batch, 14]` logits

**Serving script:** `llm/serve_vllm.sh`（vLLM + bitsandbytes 4-bit）

---

## Pending

| Phase | 內容 |
|-------|------|
| Phase 7 | Pipeline 整合（immediate label output + async report generation）|
| FL | NVFlare + kind，影像模型 + LLM，各 3 clients × 100 rounds，FedAvg |
