# Inference Serving Strategy

## LLM 推論框架選型決策樹

```
請求長度固定？工作負載可預測？
  Yes → TRT-LLM INT4 AWQ
  No  → vLLM + AWQ 量化模型

VRAM 吃緊（要跑更多 concurrent）？
  → 優先 INT4，不論哪個 serving 框架

Online API serving？
  → vLLM（PagedAttention 處理突發請求）

夜間批次？
  → TRT-LLM 靜態批次 or vLLM continuous batch
  → 效能差距 10-30%，工程複雜度差距更大
```

## 精度選型原則

| 模型類型 | 推薦精度 | 原因 |
|---------|---------|------|
| 影像分類（DenseNet） | TRT INT8 | 分類任務對量化不敏感 |
| 影像分割（SegResNet） | TRT FP16 | 像素級輸出，INT8 邊界細節損失 |
| LLM（Phi-3.5-mini） | INT4 AWQ | 語意 argmax 對量化誤差容忍度高 |

## TRT-LLM vs vLLM

| 維度 | TRT-LLM | vLLM |
|------|---------|------|
| 純效能（相同條件） | +10-30% | 基準 |
| 動態請求彈性 | 較低 | 高（PagedAttention） |
| 部署複雜度 | 高（需編譯） | 低 |
| 適合場景 | 固定負載、極限效能 | Online API、混合負載 |
| NVIDIA NIM 底層 | TRT-LLM | - |

## Latency 現實（RTX 3060）

| 元件 | 精度 | 單次耗時 |
|------|------|---------|
| DenseNet-121 | TRT INT8 | < 5ms |
| Phi-3.5-mini | TRT-LLM FP16 | ~15s / 300 tokens |
| Phi-3.5-mini | TRT-LLM INT4 | ~5s / 300 tokens |
| Phi-3.5-mini | vLLM + AWQ batch 30 | ~0.6s effective |

影像端不論任何優化，latency 佔比 < 1%；LLM 是唯一瓶頸。
