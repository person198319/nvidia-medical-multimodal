# Phase 7 NVFlare FL 部署踩坑紀錄

> **Job 正在跑：`6edaaf07`（20 rounds，Round 2+ 正常進行中）**
> 記錄所有從零到成功的地雷，方便 NVIDIA SA 面試解說與重現。

---

## 地雷 1：kubeconfig port 失效

| 項目 | 內容 |
|------|------|
| **問題** | `kubectl get nodes` 出現 `dial tcp 127.0.0.1:44907: connection refused` |
| **原因** | kind cluster containers 重啟後，API server 的 host port 重新分配（Docker 每次啟動 kind worker 都會選新 port） |
| **解法** | `kind export kubeconfig --name fl-cluster` 重新匯出，kubeconfig 會自動更新為最新 port |
| **建議作法** | 在 `.bashrc` 加 alias：`alias kre='kind export kubeconfig --name fl-cluster'` |

---

## 地雷 2：pandas 在 pod 中未安裝

| 項目 | 內容 |
|------|------|
| **問題** | `ModuleNotFoundError: No module named 'pandas'` — job 立即失敗 |
| **原因** | `Dockerfile.fl` 已加入 pandas，但 image 是在加入前 build 的；新 cluster 從舊 image 載入 |
| **解法（短期）** | `kubectl exec -n flare-sites <pod> -- pip install pandas --quiet` 在 3 個 pod 分別安裝 |
| **解法（長期）** | 重 build image：`docker build -f docker/Dockerfile.fl -t flare-fl:latest .`，`kind load docker-image flare-fl:latest --name fl-cluster` |
| **建議作法** | 每次 rebuild image 後立即 load 並 rollout restart，避免 runtime 安裝的不穩定性 |

---

## 地雷 3：Phi-3-mini 三個 site 同時下載 → GPU OOM

| 項目 | 內容 |
|------|------|
| **問題** | 3 個 site pod 同時在 `initialize()` 下載並載入 7.6GB Phi-3-mini，共享單一 12GB GPU → VRAM OOM |
| **原因** | `initialize()` 在收到第一個 task 時執行（所有 site 幾乎同時），NVFlare scatter phase 平行分發 task |
| **解法** | (1) **Lazy loading**：把 Phi-3 載入移到 `_ensure_lora_loaded()` 方法，只在實際需要訓練時才呼叫。(2) **lora_sites 參數**：只有指定的 site（如 site-1）才訓練 LoRA，其他 site 送 zero LoRA diff |
| **建議作法** | 真實部署中各 site 有獨立 GPU，不會有此問題；demo 環境中加 `lora_sites` 參數明確宣告哪些 site 有 LLM 能力（符合真實 FL heterogeneous federation 場景） |

---

## 地雷 4：labels.csv 儲存 Windows 絕對路徑

| 項目 | 內容 |
|------|------|
| **問題** | `FileNotFoundError: /data/data/openi/E:\claude\...\10_IM-0002-1001.dcm.png` |
| **原因** | `labels.csv` 的 `image_path` 欄位是 Windows 絕對路徑（`E:\claude\...`）。Linux pod 中 `pathlib.Path('E:\\...')` 把整個 Windows path 視為「單一檔名」（`\` 不是 Linux 路徑分隔符） |
| **解法** | `img_path.replace("\\", "/")` 先正規化，再取 `.name` 得到純檔名；`Path(img_path.replace("\\", "/")).name` |
| **建議作法** | 資料前處理時，`labels.csv` 應只儲存相對路徑（如 `images/1_IM-0001-3001.dcm.png`）或純檔名，避免平台路徑差異 |

---

## 地雷 5：labels.csv 有 104 筆 image_path 為 NaN

| 項目 | 內容 |
|------|------|
| **問題** | `AttributeError: 'float' object has no attribute 'replace'` — pandas 讀 NaN cell 為 float |
| **原因** | 3955 筆 labels 中有 104 筆無對應圖像（image_path 欄位空白），pandas 自動讀成 NaN（float） |
| **解法** | Dataset `__init__` 加過濾：`df = df[df["uid"].isin(uids) & df["image_path"].notna()]` |
| **建議作法** | 前處理階段就清理無效資料，或在 `ChestXrayImageDataset` 初始化時印 warning 告知跳過筆數 |

---

## 地雷 6：BatchNorm running statistics 進入 global weights → aggregator 產生 numpy scalar

| 項目 | 內容 |
|------|------|
| **問題** | Round 1+ 出現 `TypeError: expected np.ndarray (got numpy.float64)` — DXO 拒絕 numpy scalar |
| **原因** | DenseNet BatchNorm 有 `num_batches_tracked`（0-d int64 tensor）和 `running_mean/var`（1-d float tensor）。`int_tensor + float_diff` 在 numpy 中產生 scalar 而非 ndarray。`InTimeAccumulateWeightedAggregator` 做 weighted sum 時，0-d int + float diff → numpy.float64 scalar，而非 ndarray |
| **解法** | 從 global weights 排除這三類 key：`num_batches_tracked`, `running_mean`, `running_var`。在 `build_global_weights()`、`train()` weight diff 計算、`_load_densenet_from_global()` 三處同步排除。load 時用 `strict=False` 允許缺少這些 key（各 site 自行維護） |
| **建議作法** | FL 聚合 **只同步可學習參數**（weight, bias），不同步 running statistics 和 num_batches_tracked。可用 `model.named_parameters()` 代替 `state_dict()` 來確保只取可學習參數 |

---

## 地雷 7：torch.from_numpy 不接受 numpy scalar（0-d array）

| 項目 | 內容 |
|------|------|
| **問題** | `TypeError: expected np.ndarray (got numpy.float64)` 在 `_load_densenet_from_global` |
| **原因** | `np.ndarray.numpy()` 對 0-d tensor 回傳 numpy scalar（如 `np.float64(100.0)`），而 `torch.from_numpy(scalar)` 失敗 |
| **解法** | 改用 `torch.tensor(np.asarray(v, dtype=np.float32))` — `torch.tensor` 可接受 scalar 和 ndarray |
| **建議作法** | 在所有 `torch.from_numpy(v)` 呼叫前先確認 `v` 是 ndarray：`assert isinstance(v, np.ndarray), type(v)` |

---

## 地雷 8：NVFlare ModelLearnable 缺少 META key

| 項目 | 內容 |
|------|------|
| **問題** | `invalid model learnable: missing meta` — server 啟動失敗 |
| **原因** | `DualModelPersistor.load_model()` 回傳 `ModelLearnable` 但未設 `ModelLearnableKey.META` |
| **解法** | `ml[ModelLearnableKey.META] = {}` 必須設定（即使空 dict） |
| **建議作法** | 繼承 `ModelPersistor` 時永遠設定 `WEIGHTS` 和 `META` 兩個 key |

---

## 地雷 9：Windows symlink / junction 穿不過 Docker/DrvFs 層

| 項目 | 內容 |
|------|------|
| **問題** | 用 `mklink /J` 或 `ln -sfn` 建立捷徑讓 kind worker 看到資料，但 pod 內看不到任何檔案 |
| **原因** | kind worker 是 Docker container，透過 DrvFs 掛載 Windows 磁碟。Windows NTFS junction 和 WSL symlink 對 Docker/DrvFs 是不透明的，container 只看到空目錄 |
| **解法** | 使用真實目錄路徑作為 `kind-config.yaml` 的 `extraMounts.hostPath`；需要重建 cluster |
| **建議作法** | kind cluster 的 `extraMounts` 要在建立時規劃好，設計時先確認所有資料都在真實路徑 |

---

## 地雷 10：FL client pod 只有 /dev/dxg 但沒有 CUDA 環境變數

| 項目 | 內容 |
|------|------|
| **問題** | pod 內 `nvidia-smi` 失敗，以為 GPU 不可用 |
| **原因** | `kubectl exec` 不繼承 pod 啟動 command 中設的 `LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH`。但 nvflare process 啟動時已設好，所以 CUDA 可用 |
| **解法** | 在 fl-clients.yaml 加 `env: - name: LD_LIBRARY_PATH value: /usr/lib/wsl/lib` 讓環境變數成為 pod level env（不依賴 startup script） |
| **建議作法** | 用 `kubectl exec -- env | grep LD_LIBRARY_PATH` 確認，或用 pod spec 的 `env` 設定而非 command 中 export |

---

## 地雷 11：nemo/train.jsonl 無 uid 欄位 → ReportDataset 0 筆

| 項目 | 內容 |
|------|------|
| **問題** | Round 5（首次 LoRA 訓練）出現 `ValueError: num_samples should be a positive integer value, but got num_samples=0` |
| **原因** | `nemo/train.jsonl` 由 NeMo 生成，格式為 `{"input": ..., "output": ...}`，無 `uid` 欄位。`ChestXrayReportDataset` 用 `uid_set` 過濾時，`item.get("uid", "") == ""`，`"" not in uid_set` → 全部跳過 |
| **解法** | `data_utils.py` 加一個條件：只在 uid 非空時才過濾：`if uid_set and uid and uid not in uid_set: continue` |
| **建議作法** | NeMo 資料前處理時在每筆 JSONL 加入 `uid` 欄位；或在 `ChestXrayReportDataset` 明確說明：若 JSONL 無 uid 則對所有 site 使用完整 dataset（報告生成是 style learning，非 patient-specific） |

---

## 地雷 12：LoRA 每輪 1127 steps → 單輪 ~130 分鐘（GPU 100% 但 demo 無法完成）

| 項目 | 內容 |
|------|------|
| **問題** | Round 5 LoRA 訓練啟動後，GPU 長期 100% 使用（12026/12288 MB），單輪預估 ~130 分鐘，20 rounds 總計 ~33 小時 |
| **原因** | `nemo/train.jsonl` 2255 筆，`lora_train_batch_size=2` → 1127 steps/epoch；無 step limit |
| **解法** | 加 `max_lora_steps: 50` 參數：每輪只做 50 steps（約 6 分鐘），整個 20 round 約 2-3 小時 |
| **建議作法** | FL LoRA 訓練應設 `max_lora_steps`：真實多 GPU 部署可放寬，單 GPU demo 需限制；參數化讓 SA 展示時可調整 |

---

## 當前 Phase 7 FL 訓練架構

```
Server (fl-server)
  └── DualModelPersistor: DenseNet-121 + Phi-3-mini LoRA global weights
  └── InTimeAccumulateWeightedAggregator (WEIGHT_DIFF)
  └── ScatterAndGather: 20 rounds, min_clients=3

Clients (site-1, site-2, site-3)
  ├── Rounds 0-4 (warmup): DenseNet 訓練 + zero LoRA diff
  ├── Rounds 5-19: site-1 訓練 DenseNet + LoRA；site-2/3 只訓練 DenseNet
  └── FL_SPLITS_JSON: /data/data/openi/processed/fl_splits.json
      (nvidia-medical-stack 掛載為 /data)
```

---

## 重現步驟（從頭到尾）

```bash
# 1. 確認 kind cluster 存在且 kubeconfig 正確
kind export kubeconfig --name fl-cluster
kubectl get nodes

# 2. 確認 pods 跑起來
kubectl get pods -n flare-system
kubectl get pods -n flare-sites

# 3. 安裝 pandas（每次 pod restart 後需重裝，直到 image rebuild）
for pod in $(kubectl get pods -n flare-sites -o name | xargs basename -a); do
  kubectl exec -n flare-sites $pod -- pip install pandas --quiet &
done
wait

# 4. 確認 port-forward
kubectl port-forward -n flare-system svc/fl-server 8003:8003 &

# 5. 加 hosts entry（只需一次）
echo '127.0.0.1 fl-server.flare-system.svc.cluster.local' | sudo tee -a /etc/hosts

# 6. 提交 job
wsl python3 -c "
from nvflare.fuel.flare_api.flare_api import new_secure_session
sess = new_secure_session('admin@nvidia.com', '/mnt/e/claude/fl-kind/provision_workspace/fl_project/prod_00/admin@nvidia.com', timeout=30.0)
print(sess.submit_job('/mnt/e/claude/nvidia-medical-stack/projects/chest-xray-report/fl/jobs/chest_xray_report_fl'))
sess.close()
"
```
