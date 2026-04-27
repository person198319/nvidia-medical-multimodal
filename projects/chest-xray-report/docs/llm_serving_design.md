# LLM Serving 選型紀錄

**決策日期：** 2026-04-20  
**適用模型：** Phi-3.5-mini-instruct（merged LoRA，7.1GB FP16）  
**硬體：** RTX 3060 12GB，SM 8.6（Ampere）

---

## 一、INT8 vs INT4

LLM 量化**直接選 INT4，不做 INT8**。

| 精度 | VRAM 節省 | 精度損失 | 結論 |
|------|----------|---------|------|
| FP16 | — | 基準 | 7.1GB，3060 勉強 |
| INT8 | 50% | 小 | ~3.5GB，省得不夠划算 |
| **INT4** | **75%** | 可接受 | **~2.3GB，主流選擇** |

INT8 是影像模型的甜蜜點（TRT INT8 vs FP16 差距明顯），但 LLM 的 argmax 解碼對精度容忍度高，INT4 已是業界標準。

---

## 二、INT4 量化方式比較

### 三種主流方法

| | GPTQ | **AWQ** | bitsandbytes（NF4）|
|--|------|---------|-------------------|
| 演算法 | Hessian 補償誤差 | 保護關鍵 activation channel（1%不壓縮） | 假設常態分佈，NF4 編碼 |
| 校準資料 | 需要（128 samples）| 需要 | **不需要** |
| 量化速度 | 數分鐘 | 10–30 分鐘 | **即時（load 時）** |
| 推論效能 | 高 | **最高** | 較低（純軟體）|
| 精度損失 | 小 | **最小** | 小 |
| TRT-LLM 支援 | ✅ | ✅ | ❌ |
| vLLM 支援 | ✅ | ✅ | ✅ |

### 選型結論：AWQ

- 精度最好（保護關鍵權重）
- TRT-LLM 與 vLLM 雙框架皆支援
- **量化一次，兩個框架共用**

---

## 三、TRT-LLM 支援確認

查詢來源：[TRT-LLM Support Matrix](https://nvidia.github.io/TensorRT-LLM/reference/support-matrix.html)、[Phi Examples](https://github.com/NVIDIA/TensorRT-LLM/tree/main/examples/models/core/phi)

| 項目 | 結果 |
|------|------|
| Phi-3.5-mini-instruct | ✅ 官方支援（明確列於 examples README）|
| RTX 3060 SM 8.6（Ampere）| ✅ 支援 FP16/BF16/INT8/INT4 |
| INT4 AWQ on SM86 | ✅ 支援 |
| FP8 | ❌ 需 SM89+（Ada/Hopper）|

> **注意：** 上個 session 跳過 TRT-LLM 的原因是 autoawq 在 Windows 上安裝失敗（DLL 衝突 + transformers 版本不相容），**不是 TRT-LLM 本身不支援 Phi-3.5**。TRT-LLM 需在 WSL 或 Docker 環境執行。

---

## 四、vLLM AWQ 支援確認

查詢來源：[AutoAWQ - vLLM](https://docs.vllm.ai/en/latest/features/quantization/auto_awq/)

vLLM 原生支援 AWQ（`--quantization awq`），有專屬 kernel 實作。

---

## 五、Phase 5 選定架構

```
autoawq 量化（在 WSL 環境執行）
    merged model（FP16 7.1GB）→ AWQ INT4（~2.3GB）
         │
         ├─ 路線 A：TRT-LLM
         │     convert_checkpoint.py（HF → TRT-LLM）
         │     trtllm-build（INT4 AWQ engine）
         │     Triton + tensorrtllm backend
         │     → 高效能批次推論
         │
         └─ 路線 B：vLLM
               vllm serve --quantization awq
               OpenAI-compatible API（port 8000）
               → 線上 API serving
```

兩條路線都執行並對比延遲，作為面試素材。

---

## 六、延遲預估（RTX 3060）

| 方案 | 精度 | 預估延遲（300 tokens）|
|------|------|----------------------|
| TRT-LLM AWQ INT4 | INT4 | ~5s |
| vLLM AWQ INT4 | INT4 | ~3–5s（online）|
| vLLM bitsandbytes NF4（舊方案）| INT4 | ~5–8s |

> 來源：`inference_serving_strategy.md` 實測數據（舊硬體 GTX 1080 Ti 推估，RTX 3060 應更快）
