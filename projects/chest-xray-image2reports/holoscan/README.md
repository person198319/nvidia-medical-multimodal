# Phase 7-b Holoscan 串流推論

ViT-Small TRT 推論 pipeline，使用 NVIDIA Holoscan SDK 實作串流 operator 架構，
作為 Triton Inference Server（request/response）的對比實驗。

## 架構

```
ImageSourceOp                PreprocessorOp             TRTInferenceOp          ReporterOp
（模擬感測器串流）  ──image──▶  （numpy→CUDA Tensor）──tensor──▶  （vit_small_fp16/int8.engine）──result──▶  （延遲統計）
CountCondition(N)             [0,1] float32               logits (1,14)
                              batch dim added              heatmap (1,14,14)
```

### Holoscan vs Triton 設計差異

| 特性 | Holoscan | Triton |
|------|----------|--------|
| 模式 | 串流 pipeline（連續幀） | Request/Response（單次請求） |
| 平行化 | 前一幀 inference 同時下一幀 preprocess | 無 pipeline 重疊 |
| 多客戶端 | 單串流設計 | 動態 batching，高並發 |
| 適用情境 | 眼底鏡連拍、手術室即時 AI | PACS 多工作站並發 |

## Benchmark 結果（RTX 3060, batch=1, n=100+10 warmup）

| Backend | avg_ms | p95_ms | TRT_FPS | Pipeline_FPS |
|---------|--------|--------|---------|-------------|
| Holoscan FP16 | 2.46 | 3.30 | **407** | 57 |
| Holoscan INT8 | 2.96 | 7.54 | **337** | 63 |
| Triton FP16 | 5.44 | 10.46 | **184** | — |
| Triton INT8 | 5.00 | 9.95 | **200** | — |

- **TRT_FPS**：TRTInferenceOp 純推論 FPS（不含 source/preproc overhead）
- **Pipeline_FPS**：端對端吞吐量（含 source + preproc）
- Holoscan 約快 **2×**，差距來自 GXF 記憶體內傳遞 vs HTTP 序列化，底層同一顆 TRT engine
- 環境：Holoscan SDK 4.2.0、TensorRT 10.14.1.48、WSL2 Ubuntu 22.04

## 模型規格

| 項目 | 規格 |
|------|------|
| 架構 | MONAI ViT-Small（hidden=384, layers=12, heads=6） |
| 輸入 | `(1, 1, 224, 224)` float32 灰階 |
| 輸出 | `logits (1, 14)` + `heatmap (1, 14, 14)`（attention map） |
| FP16 speedup | 9.34× vs PyTorch（AUC 差 ≤0.0002） |
| INT8 speedup | 9.81× vs PyTorch（AUC 差 ≤0.0002） |
| Labels | Atelectasis, Cardiomegaly, Effusion, Infiltration, Mass, Nodule, Pneumonia, Pneumothorax, Consolidation, Edema, Emphysema, Fibrosis, Pleural Thickening, Hernia |

## 安裝

### 方式一：WSL2 pip（推薦先試）

```bash
# 在 conda monai 環境內
conda activate monai
pip install holoscan>=2.9.0
```

### 方式二：Docker（holoscan dGPU 容器）

```bash
docker pull nvcr.io/nvidia/clara-holoscan/holoscan:v2.9.0-dgpu

docker run --rm --gpus all \
  -v /mnt/e/claude/nvidia-medical-stack:/workspace \
  -e WORKSPACE_ROOT=/workspace \
  nvcr.io/nvidia/clara-holoscan/holoscan:v2.9.0-dgpu \
  python /workspace/projects/chest-xray-image2reports/holoscan/pipeline.py
```

## 執行

```bash
cd projects/chest-xray-image2reports/holoscan

# FP16 benchmark（亂數影像，100 張）
python pipeline.py --precision fp16

# INT8 benchmark
python pipeline.py --precision int8

# Demo 模式（真實 X 光影像目錄，印出每幀發現）
python pipeline.py --precision fp16 --image-dir /path/to/xray/pngs --verbose

# Holoscan vs Triton 完整比較
python benchmark.py --n-images 100
```

## 輸出

- `data/experiments/chest-xray-vit-llm/holoscan_benchmark.json` — 數值結果
- `data/experiments/chest-xray-vit-llm/holoscan_benchmark.png` — 比較圖表

## 在 Phase 7-b Pipeline 中的位置

```
Phase 7-b: MONAI ViT-Small 訓練  ✅
  ↓ TRT FP16（9.34×）/ INT8（9.81×） ✅
  ↓ Triton 多後端推論服務            ✅
  ↓ Holoscan 串流推論 pipeline       ← 本目錄
  ↓ Phi-3 LoRA 報告生成             （Step 3–5）
```

Holoscan 示範：NVIDIA 邊緣 AI 平台（IGX Orin）的串流推論架構，
與 Triton 服務模式形成設計對比——讓醫院客戶依使用情境選擇合適架構。
