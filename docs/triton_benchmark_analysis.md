# Triton Inference Server Benchmark 結果解讀

## 實驗設定

- **模型**：SegResNet（CT 肝臟 / 腫瘤分割，init_filters=32，18.8M params）
- **硬體**：RTX 3060 12GB（SM 8.6，Ampere）
- **Triton**：25.01-py3（TRT 10.8 container）
- **量測方式**：gRPC（port 8001），patch size 96×96×96，n_runs=30，n_warmup=5
- **CPU baseline**：PyTorch FP32 CPU，2428 ms/patch

---

## 結果總覽

### Table 1：直接 SDK 推論（無網路）

| Backend | 延遲（ms） | vs CPU | Mean Dice |
|---------|-----------|--------|-----------|
| PyTorch CPU FP32 | 2428 ms | 1.0× | 0.9652 |
| ONNX Runtime CPU | 3007 ms | 0.8× | 0.9653 |
| PyTorch CUDA FP32 | 79.9 ms | 30.4× | 0.9652 |
| ONNX CUDA | 82.0 ms | 29.6× | 0.9652 |
| TRT FP32 | 66.3 ms | 36.6× | 0.9652 |
| TRT FP16 | 24.0 ms | 101× | 0.9653 |
| TRT INT8 | 21.9 ms | 110× | 0.9586 |

### Table 2：Triton gRPC 端到端（含網路）

| Backend | 延遲（ms） | vs CPU |
|---------|-----------|--------|
| PyTorch .pt | 247 ms | 9.8× |
| ONNX ORT | 220 ms | 11.0× |
| TRT FP32 | 234 ms | 10.4× |
| TRT FP16 | 191 ms | 12.7× |
| TRT INT8 | 187 ms | 13.0× |

---

## 為什麼 Table 2 的差距遠小於 Table 1？

### 根本原因：資料傳輸瓶頸

每次 gRPC 推論的資料量：

```
Input:  [1, 1, 96, 96, 96] FP32 = 96³ × 4 bytes ≈ 3.2 MB
Output: [1, 3, 96, 96, 96] FP32 = 96³ × 3 × 4 bytes ≈ 9.6 MB
每次推論來回傳輸：≈ 12.8 MB
```

在 Docker WSL2 bridge 網路上，12.8 MB 的 gRPC 序列化 + 傳輸本身需要約 **150–180 ms**。
GPU 計算時間的差異（24 ms vs 68 ms）被這個固定成本完全淹沒：

```
端到端延遲組成（估算）：

PyTorch .pt：  [── gRPC + Docker overhead ≈ 167 ms ──][── GPU 80 ms ──]  = 247 ms
TRT FP32：     [── gRPC + Docker overhead ≈ 167 ms ──][── GPU 67 ms ──]  = 234 ms
TRT FP16：     [── gRPC + Docker overhead ≈ 167 ms ──][── GPU 24 ms ──]  = 191 ms
TRT INT8：     [── gRPC + Docker overhead ≈ 167 ms ──][── GPU 20 ms ──]  = 187 ms
                ← 這段所有 backend 相同 →              ← 差異在這 →
```

### 各 backend 中的 overhead 佔比

| Backend | GPU compute | gRPC overhead（估算） | overhead 佔比 |
|---------|------------|----------------------|--------------|
| TRT FP32 | 67 ms | 167 ms | 71% |
| TRT FP16 | 24 ms | 167 ms | **87%** |
| TRT INT8 | 20 ms | 167 ms | **89%** |

FP16 越快，overhead 佔比越高，Triton 數字越無法反映真實 GPU 效能。

---

## 為什麼 INT8 比 FP16 慢？（trtexec 觀察）

從 trtexec 直接重建引擎時的數據：
- TRT FP32 GPU compute：**67.1 ms**
- TRT FP16 GPU compute：**24.1 ms**（2.8× vs FP32）
- TRT INT8 GPU compute：**29.0 ms**（2.3× vs FP32，**慢於 FP16**）

INT8 未能超越 FP16 有三個原因：

**1. Ampere 的 FP16 Tensor Core 極其成熟**

RTX 3060（SM 8.6）對 FP16 有完整 Tensor Core 加速，每個 SM 的 FP16 理論算力是 FP32 的 2×。TRT 對 FP16 的 kernel 已高度優化，選 kernel 的搜索空間成熟。

**2. INT8 有 op-level fallback**

SegResNet 包含 GroupNorm、SiLU 等 activation。TensorRT 對這些 op 的 INT8 支援不完整，部分層會自動 fallback 到 FP16 或 FP32，造成精度轉換（dequantize → compute → quantize）的額外 overhead。

**3. Calibration 品質影響 kernel 選擇**

TRT INT8 量化需要代表性校準資料（IInt8EntropyCalibrator2）。如果 calibration cache 的資料分布與實際推論資料不夠接近，TRT 選出的 INT8 kernel 可能不是最優路徑，甚至觸發更多 fallback。

**結論**：在 3D 醫療影像分割模型上，FP16 通常是速度 / 精度 / 穩定性的最佳平衡點。INT8 適合對頻寬敏感、可接受精度損失（Dice -0.7%）的高吞吐場景。

---

## 兩種數字各自的意義

| 指標 | 適用問題 | 何時使用 |
|------|---------|---------|
| **trtexec GPU compute** | 「這塊 GPU 的計算極限是多少？」 | 選擇推論精度、比較架構、估算吞吐 |
| **Triton gRPC 端到端** | 「實際部署後客戶端感受到的延遲是多少？」 | 系統設計、SLA 定義、網路優化 |

兩者回答不同問題，都有價值，不能互相取代。

---

## 如何讓 Triton 數字更接近 GPU 極限？

### 方向 A：CUDA Shared Memory（同機器最優）

當客戶端與 Triton 在同一台機器時，可以用 CUDA shared memory 傳遞張量，完全繞過 gRPC 序列化：

```python
import tritonclient.utils.cuda_shared_memory as cshm

# 配置 shared memory region（一次性成本）
shm_handle = cshm.create_shared_memory_region("input_shm", byte_size, 0)

# 推論時直接寫入 shared memory，不做 CPU→gRPC→CPU 序列化
cshm.set_shared_memory_region(shm_handle, [input_data])

inp = triton_grpc.InferInput("input", shape, "FP32")
inp.set_shared_memory("input_shm", byte_size)
```

預期效果：12.8 MB 傳輸成本從 ~167 ms 降至 ~2–5 ms，Triton 數字將接近 trtexec。

### 方向 B：縮小 patch size 或增加 batch

若臨床場景允許使用較小的 ROI（如 64×64×64），資料量從 12.8 MB 降至 2.4 MB，overhead 佔比大幅下降：

```
64³ patch：Input 0.4 MB + Output 1.2 MB = 1.6 MB  → overhead ~20 ms
96³ patch：Input 3.2 MB + Output 9.6 MB = 12.8 MB → overhead ~167 ms
```

### 方向 C：HTTP/2 streaming 或 binary 格式

Triton 支援 binary tensor data（`--binary-data` flag），可減少 protobuf 序列化 overhead 約 20–40%。

---

## 臨床部署建議

| 場景 | 推薦精度 | 理由 |
|------|---------|------|
| 即時術中導航（< 50 ms） | TRT FP16 + CUDA SHM | 最低延遲，Dice 不損失 |
| 常規影像報告（< 500 ms） | TRT FP16 via Triton gRPC | 平衡速度與部署簡便性 |
| 大量批次處理（吞吐優先） | TRT INT8 | 最高 QPS，Dice -0.7% 臨床可接受 |
| 研究 / 實驗 | ONNX Runtime | 最佳可移植性，無需 TRT 環境 |
