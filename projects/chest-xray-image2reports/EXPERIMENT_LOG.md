# Phase 7-b 實驗記錄

**專案名稱**：Chest X-ray Report Generation — MONAI ViT + Phi-3 LoRA 串接推論  
**目標**：展示 NVIDIA 完整工具鏈（MONAI → TensorRT → NeMo → TRT-LLM → Triton）  
**硬體**：RTX 3060 12GB / Windows 11 / WSL2 / Docker Desktop  
**完成日期**：2026-04-27

---

## 目錄

1. [架構設計](#架構設計)
2. [Step 1：MONAI ViT 微調](#step-1monai-vit-微調)
3. [Step 2：TRT FP16/INT8 Export + Benchmark](#step-2trt-fp16int8-export--benchmark)
4. [Step 3：LLM 訓練資料準備](#step-3llm-訓練資料準備)
5. [Step 4：Phi-3-mini LoRA 微調](#step-4phi-3-mini-lora-微調)
6. [Step 5：TRT-LLM 打包 + Benchmark](#step-5trt-llm-打包--benchmark)
7. [Step 6：Triton 5-Combo Pipeline Benchmark](#step-6triton-5-combo-pipeline-benchmark)
8. [雷點總整理](#雷點總整理)
9. [最終結果匯總](#最終結果匯總)

---

## 架構設計

```
OpenI X-ray Images (3,955 張)
        │
        ▼
┌─────────────────────┐
│  MONAI ViT-Small    │  Step 1: 訓練
│  (14 labels, AUC)   │
└─────────────────────┘
        │ best.pt
        ▼
┌─────────────────────┐
│  TensorRT FP16/INT8 │  Step 2: 加速 9.34x / 9.81x
│  + Triton 部署      │  Step 6: HTTP 推論 13ms
└─────────────────────┘
        │ risk probs + heatmap
        ▼
┌─────────────────────┐
│  Prompt Builder     │  Step 3: [FINDINGS] + [KEY REGIONS]
│  → llm_*.jsonl      │  2,902 筆 messages format
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│  Phi-3-mini LoRA    │  Step 4: NeMo container (HF PEFT)
│  (3.8B, 3 epochs)   │  train_loss=0.8864
└─────────────────────┘
        │ best/
        ▼
┌─────────────────────┐
│  LoRA Merge         │  Step 5a: CPU merge, 7.1 GB
│  TRT-LLM Build      │  Step 5b: bf16 engine, 7.3 GB
│  HF vs TRT-LLM      │  Step 5c: 3.80x speedup
└─────────────────────┘
        │
        ▼
  5-Combo Benchmark   Step 6: Triton ViT + TRT-LLM
  最佳：E = 3.78x
```

### 設計原則
- **兩側獨立優化**（非 VLM）：影像端和語言端各自加速，方便單獨替換
- **ViT 原生 attention map**：`save_attn=True`，不需要 GradCAM 事後計算
- **Prompt 語義化**：`[FINDINGS]` 高/中/低風險 + `[KEY REGIONS]` 解剖區域，比純數字更具臨床語意

---

## Step 1：MONAI ViT 微調

### 目標
在 OpenI 資料集（3,955 張胸腔 X 光）上訓練 ViT-Small，做 14 標籤多標籤分類，並輸出 attention heatmap。

### 環境
- Image：`phase7b-vit`（自建 Docker image）
- 基底：PyTorch 2.6.0+cu126 + MONAI 1.5.2

### 模型設計

```python
# model.py 的關鍵設計
class ChestViT(nn.Module):
    def __init__(self):
        self.vit = ViT(
            in_channels=1,          # 灰階 X 光
            img_size=224,
            patch_size=16,          # 14×14 patches
            hidden_size=384,
            mlp_dim=1536,
            num_layers=12,
            num_heads=6,
            num_classes=14,
            save_attn=True,         # 關鍵：保存 attention weights
        )
    
    def forward_with_attn(self, x):
        logits, _ = self.vit(x)
        attn = self.vit.blocks[-1].attn.att_mat  # (B, heads, N+1, N+1)
        attn_cls = attn[:, :, 0, 1:]             # [CLS]→patches
        heatmap = attn_cls.mean(dim=1).reshape(x.shape[0], 14, 14)
        return logits, heatmap
```

### 結果
- Best epoch：34
- val AUC：**0.6106**（OpenI 小資料集，從零訓練，基準合理）
- Checkpoint：`models/checkpoints/chest-xray-vit/best.pt`

---

## Step 2：TRT FP16/INT8 Export + Benchmark

### 目標
將 ViT-Small 匯出為 ONNX，再用 TensorRT 建立 FP16 和 INT8 engine，比較推論速度。

### ONNX Export 設計

```python
# export_trt.py 的 _ExportWrapper
class _ExportWrapper(nn.Module):
    def forward(self, x):
        logits, _ = self.model.vit(x)
        attn = self.model.vit.blocks[-1].attn.att_mat
        attn_cls = attn[:, :, 0, 1:]
        # 關鍵：用 reshape(-1, 14, 14) 而非 x.shape[0]
        # ONNX tracing 無法處理 tensor.shape 作為動態 reshape 參數
        heatmap = attn_cls.mean(dim=1).reshape(-1, self.patches_side, self.patches_side)
        return logits, heatmap

torch.onnx.export(
    wrapper, dummy, onnx_path,
    input_names=["input"],
    output_names=["logits", "heatmap"],
    dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}, "heatmap": {0: "batch"}},
    opset_version=17,
)
```

### INT8 Calibration

```python
# IInt8EntropyCalibrator2 實作
class ViTInt8Calibrator(trt.IInt8EntropyCalibrator2):
    def get_batch(self, names):
        if self._cur_batch_idx >= self._n_batches:
            return None
        # 從 val set 取 batch，轉為 CUDA tensor
        batch = self._get_batch()
        self._cur_batch = batch.contiguous().cuda()
        return [self._cur_batch.data_ptr()]  # 注意：回傳 list，不是 tuple
```

### Benchmark 結果

| Backend | mean_ms (batch=1) | FPS | 加速 | mean_ms (batch=8) | FPS |
|---------|-------------------|-----|------|-------------------|-----|
| PyTorch | 26.46 | 37.8 | 1.00x | 3.40 | 294 |
| TRT FP16 | 2.73 | 366 | **9.34x** | 0.52 | 1,918 |
| TRT INT8 | 2.44 | 410 | **9.81x** | 0.51 | 1,951 |

AUC 差異可忽略（PyTorch 0.6108 / TRT FP16 0.6107 / TRT INT8 0.6106）。

### 雷點 1：tensorrt-cu12 vs tensorrt

**問題**：`pip install tensorrt` 預設安裝 `tensorrt-cu13`（CUDA 13 版本），在 CUDA 12.6 基底上 INT8 calibration 會 crash：
```
CUDA driver error: device not ready (in calibrator.cpp::add::797)
```

**解法**：Dockerfile 明確指定 `tensorrt-cu12`：
```dockerfile
RUN pip3 install --no-cache-dir tensorrt-cu12
```

### 雷點 2：onnx 套件缺少

**問題**：`torch.onnx.export` 需要 `onnx` 套件，但 TRT pip 安裝不帶此依賴：
```
ModuleNotFoundError: No module named 'onnx'
```

**解法**：在 Dockerfile TRT 層之後加一層：
```dockerfile
RUN pip3 install --no-cache-dir onnx
```

### 雷點 3：ONNX 動態 batch reshape

**問題**：在 `_ExportWrapper.forward` 中用 `x.shape[0]` 做 reshape，ONNX tracing 會把 batch size 固化為常數：
```python
heatmap = attn_cls.mean(dim=1).reshape(x.shape[0], 14, 14)  # 錯誤
```

**解法**：改用 `-1` 讓 ONNX 保持動態：
```python
heatmap = attn_cls.mean(dim=1).reshape(-1, 14, 14)  # 正確
```

### 雷點 4：INT8 calibration 部分層 fallback

**現象**：INT8 校準時出現大量 "Missing required tensor" 警告，ViT Attention Gather/LayerNorm 等層缺乏 scale/zero-point。

**說明**：這是正常 PTQ 現象，TRT 自動 fallback FP16 處理這些層。Engine 仍正確運作，只是 INT8 vs FP16 速度差距只有 ~5%（而非預期的 2x）。AUC 無損失。

---

## Step 3：LLM 訓練資料準備

### 目標
用訓練好的 ViT 對 OpenI 影像做推論，將輸出轉換為結構化 prompt，作為 Phi-3 LoRA 微調的訓練資料。

### Prompt 設計

```
[FINDINGS]
High risk (>=0.50): Effusion (0.62), Cardiomegaly (0.58)
Moderate risk (0.20-0.49): Atelectasis (0.31), Consolidation (0.24)
Low/Absent (<0.20): Hernia (0.01), Pneumonia (0.03), ...

[KEY REGIONS]
right lower zone (high)
left lower zone (moderate)
cardiac region (moderate)

Generate a radiology report:
```

### JSONL 格式（messages format）

```json
{
  "messages": [
    {"role": "system", "content": "You are a radiologist..."},
    {"role": "user",   "content": "[FINDINGS]\n...\n[KEY REGIONS]\n..."},
    {"role": "assistant", "content": "Findings: ...\n\nImpression: ..."}
  ]
}
```

### 輸出
- train：2,187 筆 / val：300 筆 / test：415 筆
- 路徑：`data/openi/processed/phase7b/llm_{train,val,test}.jsonl`

---

## Step 4：Phi-3-mini LoRA 微調

### 目標
在 NeMo container 內對 Phi-3-mini-4k-instruct（3.8B）做 LoRA 微調，輸出放射科報告文字。

### 環境
- Image：`nvcr.io/nvidia/nemo:25.02`
- GPU：RTX 3060 12GB（VRAM 有限，需要精心管理）

### 關鍵設定

```python
# config.yaml
model:
  name: "microsoft/Phi-3-mini-4k-instruct"
lora:
  dim: 16
  alpha: 32
  dropout: 0.05
  target_modules: ["o_proj", "qkv_proj", "gate_up_proj", "down_proj"]
data:
  max_length: 512
  micro_batch_size: 1
  global_batch_size: 4
training:
  max_epochs: 3
  lr: 2.0e-4
```

### Tokenize 函式（重點：chat template + label masking）

```python
def tokenize(examples, tokenizer):
    for msgs in examples["messages"]:
        full_text   = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        prompt_msgs = [m for m in msgs if m["role"] != "assistant"]
        prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        
        full_enc   = tokenizer(full_text,   truncation=True, max_length=MAX_LENGTH)
        prompt_enc = tokenizer(prompt_text, truncation=True, max_length=MAX_LENGTH)
        prompt_len = len(prompt_enc["input_ids"])
        
        ids = full_enc["input_ids"]
        lbl = [-100] * prompt_len + ids[prompt_len:]  # 只對 assistant 回應計算 loss
```

### 結果
- train_loss：**0.8864**
- eval_loss：**0.9578**
- 3 epochs
- Checkpoint：`models/checkpoints/chest-xray-vit-llm/best/`

### 雷點 5：NeMo MegatronStrategy + WSL2 不相容

**問題**：NeMo 原生 LLM 微調使用 MegatronStrategy，在 WSL2 + CUDA driver API 虛擬化層下會 crash。

**解法**：改用 HF PEFT（LoraConfig + Trainer）直接在 NeMo container 內跑，不使用 NeMo 的訓練框架。

### 雷點 6：Phi-3 LoRA 訓練 OOM（gradient checkpointing 順序）

**問題**：RTX 3060 12GB 在 forward pass 時 activation memory overflow，即使 batch=1 也 crash：
```
RuntimeError: CUDA driver error: device not ready (at logits.float())
```

**解法**：gradient checkpointing 的啟用順序非常嚴格：

```python
# 正確順序（缺一不可）
model = AutoModelForCausalLM.from_pretrained(...)
model.config.use_cache = False

# 1. 必須在 PEFT 包裝【之前】啟用 gradient checkpointing
model.gradient_checkpointing_enable()

# 2. PEFT 包裝
model = get_peft_model(model, lora_cfg)

# 3. 必須在 PEFT 包裝【之後】呼叫此方法
model.enable_input_require_grads()

torch.cuda.empty_cache()  # 建議在訓練前清空
```

**為什麼順序重要**：`gradient_checkpointing_enable()` 需要在原始模型上設置 hook，PEFT 包裝後結構改變，hook 就無法正確回傳梯度。

---

## Step 5：TRT-LLM 打包 + Benchmark

### Step 5a：LoRA Merge

```python
# merge_lora.py
from peft import PeftModel

# CPU merge：3.8B × bf16 ≈ 7.7 GB，48GB RAM 足夠
base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, device_map="cpu", torch_dtype=torch.bfloat16)
model = PeftModel.from_pretrained(base, ADAPTER_PATH)
model = model.merge_and_unload()  # 合併權重
model.save_pretrained(MERGED_PATH, safe_serialization=True)
```

輸出：7.1 GB merged model（2 個 safetensors shards）

### Step 5b：TRT-LLM Engine Build

```python
# build_trtllm.py（TRT-LLM 0.17.0 high-level API）
from tensorrt_llm import LLM, BuildConfig

llm = LLM(
    model=HF_MODEL,
    build_config=BuildConfig(
        max_batch_size=4,
        max_input_len=1024,
        max_seq_len=2048,
    ),
    dtype="bfloat16",
    load_format="auto",
)
llm.save(TRTLLM_ENGINE)
```

- Build 耗時：1,223 秒（~20 分鐘；無 `strongly_typed=True` 時 kernel auto-tune 較多）
- Engine 大小：7,303 MiB

### 雷點 7：W8A16 量化需要 per_channel_scale

**問題**：嘗試用 `QuantAlgo.W8A16` 減小 engine size 以解決 VRAM 問題，但失敗：
```
RuntimeError: Required but not provided tensors: 
{'transformer.layers.0.attention.qkv.per_channel_scale', ...}
```

**原因**：W8A16（INT8 weight-only）需要每一層的量化 scale，必須事先用 `nvidia-modelopt` 做校準量化並將 scale 嵌入模型，TRT-LLM high-level API 無法自動完成這個步驟。

**最終解法**：繼續使用 bf16 engine + `KvCacheConfig(max_tokens=512)` 繞過記憶體問題（見雷點 8）。

### Step 5c：HF vs TRT-LLM Benchmark

### 雷點 8：Windows WDDM cuMemGetInfo 誤報 VRAM

**問題**：即使在全新容器（無 HF model 污染），TRT-LLM 載入 7.3 GB engine 後查詢可用 VRAM 只剩 0.03 GiB：
```
Memory usage when calculating max tokens in paged kv cache: total: 12.00 GiB, available: 0.03 GiB
Number of blocks in KV cache primary pool: 2
maxInputLen is reduced to 64
```
導致 KV cache 只有 2 blocks（128 tokens），prompt（258 tokens）超過限制。

**根本原因**：Windows WDDM 模式下，`cuMemGetInfo` 回報的是**物理剩餘** VRAM（約 30 MB），但 TRT-LLM 在 WDDM 虛擬記憶體模式下實際可用的空間遠大於此（WDDM 允許超配，分頁至系統記憶體）。

**解法**：用 `KvCacheConfig(max_tokens=N)` 直接指定 KV cache 大小，繞過 `cuMemGetInfo` 的誤報計算：
```python
from tensorrt_llm.llmapi import KvCacheConfig

llm = LLM(
    model=ENGINE_PATH,
    tokenizer=MERGED_PATH,
    kv_cache_config=KvCacheConfig(max_tokens=512),  # 強制分配，繞過誤報
)
```

**驗證**：設定 max_tokens=512 後，TRT-LLM 成功分配 0.19 GiB（8 blocks）KV cache，推論正常執行。

### 雷點 9：HF + TRT-LLM 同一進程 VRAM 污染

**問題**：原設計讓 benchmark 在同一個 Python 進程跑 HF baseline → TRT-LLM：
```python
r_hf = bench_hf(samples)    # 跑完後 del model + empty_cache()
r_trt = bench_trtllm(samples)  # 此時 TRT-LLM 載入只剩 0.03 GiB
```
即使 `del model; torch.cuda.empty_cache()` 後，PyTorch caching allocator 仍佔住實體 VRAM，TRT-LLM 無法取得足夠空間。

**解法**：分兩個獨立容器執行：
```powershell
# 容器 1：HF baseline
docker run ... benchmark_llm.py --backend hf

# 容器 2：TRT-LLM（乾淨 VRAM）
docker run ... benchmark_llm.py --backend trtllm

# 容器 3：合併結果
docker run ... benchmark_llm.py --backend compare
```

### Benchmark 最終結果

| Backend | avg_ms | p50_ms | p95_ms | tok/s |
|---------|--------|--------|--------|-------|
| HF_baseline | 5,123 | 4,625 | 11,431 | 8.3 |
| TRT-LLM_bf16 | 1,349 | 1,204 | 3,934 | 29.1 |
| **Speedup** | | | | **3.80x** |

---

## Step 6：Triton 5-Combo Pipeline Benchmark

### 目標
將 ViT TRT engines 部署到 Triton Inference Server，組合 5 種 (ViT backend, LLM backend) 配置，測量端對端 pipeline 延遲。

### Triton Model Repository 結構

```
triton/triton_models/
├── vit_fp16/
│   ├── config.pbtxt
│   └── 1/
│       └── model.plan   # trtexec 在 Triton container 重建
└── vit_int8/
    ├── config.pbtxt
    └── 1/
        └── model.plan
```

### config.pbtxt 範例

```protobuf
name: "vit_fp16"
backend: "tensorrt"
max_batch_size: 8

input  [{ name: "input",   data_type: TYPE_FP32, dims: [1, 224, 224] }]
output [{ name: "logits",  data_type: TYPE_FP32, dims: [14] },
        { name: "heatmap", data_type: TYPE_FP32, dims: [14, 14] }]

dynamic_batching {
  preferred_batch_size: [1, 4, 8]
  max_queue_delay_microseconds: 100
}
instance_group [{ kind: KIND_GPU, count: 1, gpus: [0] }]
```

### 雷點 10：TRT Engine Serialization Version 不相容

**問題**：phase7b-vit container 建的 engine（TRT 10.15.1.29 / serialization version 240）與 tritonserver:25.01（TRT 10.8.0 / serialization version 239）不相容：
```
IRuntime::deserializeCudaEngine: Error Code 1: Serialization
(Version tag does not match. Note: Current Version: 239, Serialized Engine Version: 240)
```

**根本原因**：TRT engine 的序列化格式在 minor version 之間不保證相容。

**解法**：在 Triton container 內用 `trtexec` 從 ONNX 重建 Triton 相容的 engine：
```powershell
docker run --rm --gpus all \
  -v "path/to/onnx:/workspace/exported" \
  -v "triton_repo:/models" \
  nvcr.io/nvidia/tritonserver:25.01-py3 \
  /usr/src/tensorrt/bin/trtexec \
    --onnx=/workspace/exported/vit_small.onnx \
    --saveEngine=/models/vit_fp16/1/model.plan \
    --fp16 \
    --minShapes=input:1x1x224x224 \
    --optShapes=input:4x1x224x224 \
    --maxShapes=input:8x1x224x224
```

**注意**：`trtexec` 路徑在 tritonserver image 中為 `/usr/src/tensorrt/bin/trtexec`，不在 PATH 中。

### 雷點 11：tritonclient import 路徑錯誤

**問題**：
```python
from tritonclient.utils import InferInput  # ModuleNotFoundError
```

**正確做法**：
```python
import tritonclient.http as httpclient
inp = httpclient.InferInput("input", shape, "FP32")
out = httpclient.InferRequestedOutput("logits")
```

### 雷點 12：tritonserver image 未預裝 tritonclient

**問題**：`nvcr.io/nvidia/tritonserver:25.01-py3` 不包含 Python tritonclient package。

**解法**：在 client container 中先安裝再執行：
```bash
pip install tritonclient[http] -q && python3 bench_vit_triton.py
```

### Triton ViT Benchmark 結果（HTTP client，batch=1，n=100）

| Model | avg_ms | p50_ms | p95_ms | FPS |
|-------|--------|--------|--------|-----|
| vit_fp16 | 13.77 | 12.72 | 21.60 | 73 |
| vit_int8 | 13.08 | 11.45 | 20.59 | 76 |

說明：HTTP overhead ~11ms（含 JSON 序列化 + TCP round-trip + Triton queuing）。
純 GPU 計算時間（來自 trtexec 測量）：FP16 ~3.3ms / INT8 ~3.1ms（batch=4）。

### 5-Combo Pipeline 最終結果

| Combo | ViT backend | LLM backend | ViT ms | LLM ms | Total ms | Speedup |
|-------|-------------|-------------|--------|--------|----------|---------|
| A | PyTorch 直接 | HF | 26.46 | 5,123 | 5,150 | 1.00x |
| B | Triton TRT FP16 | HF | 13.77 | 5,123 | 5,137 | 1.00x |
| C | Triton TRT INT8 | HF | 13.08 | 5,123 | 5,136 | 1.00x |
| D | Triton TRT FP16 | TRT-LLM | 13.77 | 1,349 | 1,363 | **3.78x** |
| E | Triton TRT INT8 | TRT-LLM | 13.08 | 1,349 | 1,362 | **3.78x** |

**關鍵洞察**：LLM 優化（TRT-LLM 3.80x）貢獻幾乎所有端對端加速。ViT 在整體 pipeline 中比例太小（<1%），加速效果被稀釋。

---

## Step 7：Holoscan 串流推論 Pipeline

### 目標
以 Holoscan SDK 4.2.0 實作 GXF operator DAG，對比 Triton HTTP 架構，展示同一 TRT engine 在兩種服務模式下的效能差異。

### Pipeline 架構

```
ImageSourceOp ──image──▶ PreprocessorOp ──tensor──▶ TRTInferenceOp ──result──▶ ReporterOp
（CountCondition N）      numpy→CUDA float32          execute_v2()               latency 統計
                          (1,1,224,224)                logits(1,14)
                                                        heatmap(1,14,14)
```

GreedyScheduler 使第 N 幀推論與第 N+1 幀前處理同時執行（時序上的流水線平行）。

### Benchmark 結果（RTX 3060，batch=1，n=100+10 warmup）

| Backend | avg_ms | p95_ms | TRT_FPS | 說明 |
|---------|--------|--------|---------|------|
| Holoscan FP16 | 2.46 | 3.30 | **407** | TRTInferenceOp 純推論 |
| Holoscan INT8 | 2.96 | 7.54 | **337** | TRTInferenceOp 純推論 |
| Triton FP16 | 5.44 | 10.46 | **184** | HTTP 含序列化 overhead |
| Triton INT8 | 5.00 | 9.95 | **200** | HTTP 含序列化 overhead |

Holoscan 約快 2×，差距來自 GXF 記憶體內傳遞 vs HTTP 序列化，底層同一顆 TRT engine。

### 架構決策說明

| 場景 | 選擇 | 理由 |
|------|------|------|
| 眼底篩檢連拍 30fps | Holoscan | GXF pipeline 重疊，IGX Orin 邊緣部署 |
| PACS 多工作站並發 | Triton | Dynamic batching，multi-tenant HTTP/gRPC |

### 雷點 13：TRT engine 版本不符（WSL2 TRT 10.14 vs 之前建的 10.7）

**問題**：既有 engine 用 TRT 10.7 建立，WSL2 系統 TRT 10.14.1.48 無法載入：
```
IRuntime::deserializeCudaEngine: Version tag does not match
```

**解法**：`rebuild_engines.py` — 從既有 `vit_small.onnx` 重建，跳過重新匯出 ONNX：
```bash
python3 rebuild_engines.py --onnx /workspace/models/exported/chest-xray-vit/vit_small.onnx
```

### 雷點 14：`libcudart.so.12 not found`

**問題**：WSL2 pip 安裝的 Holoscan 找不到 CUDA runtime library。

**解法**：
```bash
export LD_LIBRARY_PATH=/home/wschen/.local/lib/python3.10/site-packages/nvidia/cuda_runtime/lib
```

### 雷點 15：Holoscan stack size warning → `ulimit -s 32768`

**問題**：GXF C++ scheduler 預設 stack size 不足，啟動時出現警告並可能崩潰。

**解法**：執行前 `ulimit -s 32768`（或加入 `run.sh`）。

---

## 雷點總整理

| # | 階段 | 問題 | 根本原因 | 解法 |
|---|------|------|----------|------|
| 1 | Step 2 | INT8 calibration crash | `tensorrt-cu13` 在 CUDA 12.6 環境 | 改裝 `tensorrt-cu12` |
| 2 | Step 2 | `No module named 'onnx'` | TRT pip 不帶 onnx 依賴 | Dockerfile 加 `pip install onnx` |
| 3 | Step 2 | ONNX batch shape 固化 | `reshape(x.shape[0], ...)` 被 tracing 固化 | 改 `reshape(-1, 14, 14)` |
| 4 | Step 2 | INT8 部分層 fallback FP16 | ViT attention 層缺 PTQ scale（正常現象） | 接受；AUC 無損，速度僅差 5% |
| 5 | Step 4 | NeMo MegatronStrategy crash | WSL2 CUDA driver 虛擬化層衝突 | 改用 HF PEFT fallback |
| 6 | Step 4 | Phi-3 LoRA 訓練 OOM | gradient checkpointing 啟用順序錯誤 | enable 在 PEFT 前；enable_input_require_grads 在 PEFT 後 |
| 7 | Step 5b | W8A16 量化失敗 | 缺少 per_channel_scale（需 modelopt 預校準） | 改用 bf16 + KvCacheConfig 繞過 |
| 8 | Step 5b/c | TRT-LLM KV cache 只有 2 blocks | Windows WDDM `cuMemGetInfo` 誤報僅 0.03 GiB 可用 | `KvCacheConfig(max_tokens=512)` 強制分配 |
| 9 | Step 5c | HF 後 TRT-LLM VRAM 不足 | PyTorch allocator 同進程污染 | 分兩個獨立容器執行 |
| 10 | Step 6 | Triton 無法載入 TRT engine | engine serialization version 240 vs 239 | 在 Triton container 用 `trtexec` 重建 |
| 11 | Step 6 | `ImportError: InferInput` | 應從 `tritonclient.http` 導入，非 `utils` | 修正 import 路徑 |
| 12 | Step 6 | `No module named 'tritonclient'` | tritonserver image 未預裝 client | `pip install tritonclient[http]` |
| 13 | Step 7 | TRT engine version mismatch | WSL2 TRT 10.14 vs 舊 engine TRT 10.7 | `rebuild_engines.py` 從 ONNX 重建 |
| 14 | Step 7 | `libcudart.so.12 not found` | pip Holoscan 找不到 CUDA runtime | export `LD_LIBRARY_PATH` |
| 15 | Step 7 | GXF stack size warning | 預設 stack 不足 | `ulimit -s 32768` |

---

## 最終結果匯總

### ViT 推論加速（RTX 3060，batch=1）

| Backend | mean_ms | FPS | 加速 |
|---------|---------|-----|------|
| PyTorch | 26.46 | 37.8 | 1.00x |
| TRT FP16 | 2.73 | 366 | **9.34x** |
| TRT INT8 | 2.44 | 410 | **9.81x** |

### LLM 推論加速（N=20 samples，max_new_tokens=256）

| Backend | avg_ms | p50_ms | p95_ms | tok/s | 加速 |
|---------|--------|--------|--------|-------|------|
| HF_baseline | 5,123 | 4,625 | 11,431 | 8.3 | 1.00x |
| TRT-LLM_bf16 | 1,349 | 1,204 | 3,934 | 29.1 | **3.80x** |

### 端對端 Pipeline（Triton ViT + LLM）

| Combo | Total ms | vs baseline |
|-------|----------|-------------|
| A：PyTorch + HF | 5,150 | 1.00x |
| B：Triton FP16 + HF | 5,137 | 1.00x |
| C：Triton INT8 + HF | 5,136 | 1.00x |
| D：Triton FP16 + TRT-LLM | 1,363 | **3.78x** |
| E：Triton INT8 + TRT-LLM | 1,362 | **3.78x** |

### Holoscan vs Triton 推論架構比較（Step 7）

| Backend | avg_ms | p95_ms | TRT_FPS | 架構 |
|---------|--------|--------|---------|------|
| Holoscan FP16 | 2.46 | 3.30 | **407** | GXF in-memory |
| Holoscan INT8 | 2.96 | 7.54 | **337** | GXF in-memory |
| Triton FP16 | 5.44 | 10.46 | **184** | HTTP req/resp |
| Triton INT8 | 5.00 | 9.95 | **200** | HTTP req/resp |

### 展示的 NVIDIA 工具鏈

| 工具 | 用途 | 版本 |
|------|------|------|
| MONAI | ViT 醫療影像訓練 | 1.5.2 |
| TensorRT | ViT FP16/INT8 加速 | 10.14.1.48（WSL2）|
| NeMo container | Phi-3 LoRA 訓練環境 | nvcr.io/nvidia/nemo:25.02 |
| TRT-LLM | Phi-3 LLM 推論加速 | 0.17.0 |
| Triton Inference Server | ViT HTTP 推論服務 | 2.54.0（tritonserver:25.01-py3）|
| **Holoscan SDK** | **ViT 串流推論 pipeline** | **4.2.0（WSL2 pip）**|

---

## 環境備忘

### Docker 執行模板

```powershell
# ViT 訓練/推論（phase7b-vit image）
docker run --gpus all --rm \
  -v "E:/claude/nvidia-medical-stack:/workspace" \
  phase7b-vit python /workspace/vit_classifier/<script>.py

# NeMo LLM 訓練（nemo:25.02）
docker run --rm --gpus all \
  -v "E:/claude/nvidia-medical-stack:/workspace/data" \
  -v "E:/claude/hf_cache:/root/.cache/huggingface" \
  -v ".../llm:/workspace/scripts" \
  -e HF_HOME=/root/.cache/huggingface \
  -e TOKENIZERS_PARALLELISM=false \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --shm-size=8g \
  nvcr.io/nvidia/nemo:25.02 python /workspace/scripts/<script>.py

# Triton Server
docker run --rm --gpus all \
  --name triton-phase7b \
  -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  -v ".../triton_models:/models" \
  nvcr.io/nvidia/tritonserver:25.01-py3 \
  tritonserver --model-repository=/models

# Triton Client（同一 tritonserver image）
docker run --rm \
  --add-host=host.docker.internal:host-gateway \
  nvcr.io/nvidia/tritonserver:25.01-py3 \
  bash -c "pip install tritonclient[http] -q && python3 bench.py --url host.docker.internal:8000"
```

### 關鍵路徑

```
E:\claude\nvidia-medical-stack\
├── models\
│   ├── checkpoints\
│   │   ├── chest-xray-vit\best.pt
│   │   └── chest-xray-vit-llm\
│   │       ├── best\          (LoRA adapter)
│   │       ├── merged\        (7.1 GB merged model)
│   │       └── trtllm_engine\ (7.3 GB TRT-LLM bf16)
│   └── exported\chest-xray-vit\
│       ├── vit_small.onnx
│       ├── vit_small_fp16.engine
│       └── vit_small_int8.engine
├── experiments\chest-xray-vit-llm\
│   ├── llm_benchmark.json        (HF + TRT-LLM 合併)
│   ├── triton_vit_benchmark.json (Triton ViT 結果)
│   └── pipeline_5combo.json      (5-combo 最終結果)
└── data\openi\processed\phase7b\
    ├── llm_train.jsonl (2,187 筆)
    ├── llm_val.jsonl   (300 筆)
    └── llm_test.jsonl  (415 筆)
```
