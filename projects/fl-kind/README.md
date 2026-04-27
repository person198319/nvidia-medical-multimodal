# fl-kind — NVFlare Federated Learning on kind (Kubernetes in Docker)

## 架構總覽

```
E:\claude\fl-kind\
├── kind-config.yaml          ← kind cluster 定義（1 server + 3 clients，GPU mount）
├── project.yml               ← NVFlare provision 設定（mTLS 憑證、FQDN）
├── docker/
│   ├── Dockerfile.base       ← CUDA + Python 基底 image
│   └── Dockerfile.fl         ← flare-fl:latest（NVFlare + MONAI）
├── k8s/
│   ├── namespace.yaml        ← flare-system / flare-sites namespace
│   ├── fl-server.yaml        ← server Deployment + Service (ClusterIP)
│   ├── fl-clients.yaml       ← site-1/2/3 Deployment（GPU + PersistentDataset cache）
│   └── gpu-test-pod.yaml     ← GPU 驗證用 pod（CUDA=True 已確認）
├── jobs/
│   ├── ct_seg_strat_a/       ← Strategy A：5 epochs × 20 rounds
│   └── ct_seg_strat_b/       ← Strategy B：1 epoch × 100 rounds
└── provision_workspace/      ← nvflare provision 產生（含 mTLS 憑證）
    └── fl_project/prod_00/
        ├── fl-server.flare-system.svc.cluster.local/  ← server startup kit
        ├── site-1/           ← site-1 startup kit
        ├── site-2/
        ├── site-3/
        └── admin@nvidia.com/ ← admin console
```

---

## Job 結構（以 ct_seg_strat_a 為例）

```
ct_seg_strat_a/
├── meta.json                 ← deploy_map：server + 3 sites
└── app/
    ├── config/
    │   ├── config_fed_server.json  ← ScatterAndGather workflow, num_rounds=20
    │   └── config_fed_client.json  ← SegLearner, local_epochs=5
    └── custom/
        ├── seg_learner.py    ← 核心：train / validate / get_model_for_validation
        └── data_utils.py     ← load_site_datalist()
```

### 兩個 Job 差異一覽

| 參數 | Strategy A | Strategy B |
|------|-----------|-----------|
| `local_epochs` (per round) | 5 | 1 |
| `num_rounds` | 20 | 100 |
| 等效訓練量 | 5 × 20 = 100 epochs | 1 × 100 = 100 epochs |
| 聚合頻率 | 低（每 5 epoch 聚合一次）| 高（每 1 epoch 聚合一次）|

---

## 腳本間的關係

```
seg_learner.py
  ├── uses → data_utils.load_site_datalist()
  │           reads FL_SPLITS_JSON env → /data/splits/fl_splits_linux.json
  │
  ├── SegResNetModel   → PTFileModelPersistor (server side, initializes global model)
  │
  └── SegLearner.initialize()
        ├── builds SegResNetModel on GPU
        ├── PersistentDataset → cache at /fl_cache/{site_name}/train|val
        │   (kind extraMount → E:\claude\fl-kind\fl_cache\{site_name}\)
        └── AMP GradScaler + autocast (RTX 3060 Ampere FP16 Tensor Core)

      SegLearner.train(shareable)
        ├── receives global weights (DataKind.WEIGHTS) from server
        ├── local training (local_epochs iterations over train set)
        └── returns weight diff (DataKind.WEIGHT_DIFF) → InTimeAccumulateWeightedAggregator

      SegLearner.validate(shareable)
        └── sliding_window_inference → DiceMetric → returns METRICS
```

---

## 執行順序（完整部署流程）

### 前置條件（已完成）
- [x] Docker Desktop default-runtime: nvidia
- [x] WSL2 Ubuntu `/usr/lib/wsl/lib/libcuda.so.1` 存在
- [x] `E:\claude\fl-kind\fl_cache\site-{1,2,3}\` 目錄已建立
- [x] `/mnt/e/claude/nvidia-medical-ai/data/splits/fl_splits_linux.json` 已建立
- [x] `flare-fl:latest` Docker image 已建置

### Step 1：建立 kind cluster（含 GPU + 憑證 mount）

```bash
# 在 WSL2 bash 執行
kind create cluster --config /mnt/e/claude/fl-kind/kind-config.yaml

# 載入 Docker image 到所有 kind nodes
kind load docker-image flare-fl:latest --name fl-cluster
```

### Step 2：nvflare provision（產生 mTLS startup kits）

```bash
# 已完成；provision_workspace 已存在
# 若需重新產生：
cd /mnt/e/claude/fl-kind
python3 -c "
import sys
sys.argv = ['nvflare', 'provision', '-p', 'project.yml',
            '-w', 'provision_workspace']
from nvflare.cli import main; main()
"
```

### Step 3：部署 Kubernetes 資源

```bash
kubectl apply -f /mnt/e/claude/fl-kind/k8s/namespace.yaml
kubectl apply -f /mnt/e/claude/fl-kind/k8s/fl-server.yaml
kubectl apply -f /mnt/e/claude/fl-kind/k8s/fl-clients.yaml

# 等候所有 pod Ready
kubectl get pods -n flare-system -w
kubectl get pods -n flare-sites -w
```

### Step 4：驗證 GPU（可選）

```bash
kubectl apply -f /mnt/e/claude/fl-kind/k8s/gpu-test-pod.yaml
kubectl logs gpu-test
# 預期：CUDA available: True, Device name: NVIDIA GeForce RTX 3060
kubectl delete pod gpu-test
```

### Step 5：提交 FL Job（Strategy A）

```bash
# 在 WSL2 執行 admin console
cd /mnt/e/claude/fl-kind/provision_workspace/fl_project/prod_00/admin@nvidia.com/startup
python3 -m nvflare.fuel.hci.client.cli --host fl-server.flare-system.svc.cluster.local --port 8003
```

Admin console 指令：
```
submit_job /mnt/e/claude/fl-kind/jobs/ct_seg_strat_a
```

### Step 6：提交 FL Job（Strategy B）

```
submit_job /mnt/e/claude/fl-kind/jobs/ct_seg_strat_b
```

### Step 7：取得結果，產生比較圖

```bash
# 從 provision_workspace 取得 Job 結果後執行
python3 /mnt/e/claude/nvidia-medical-ai/projects/fl-kind/scripts/compare_fl_ab.py
```

---

## Cache 說明

| 層 | 路徑 | 說明 |
|----|------|------|
| E: 磁碟 | `E:\claude\fl-kind\fl_cache\site-1\train\` | Windows 實體路徑 |
| kind node | `/mnt/e/claude/fl-kind/fl_cache/site-1` → `/fl_cache/site-1` | extraMount |
| pod | `/fl_cache/site-1` | hostPath volume |
| PersistentDataset | `cache_dir=/fl_cache/site-1/train` | MONAI 磁碟 cache |

Round 0：建立磁碟 cache（~13 min/site）  
Round 1+：直接讀取（~30 sec/site）

---

## GPU 共享策略

NVFlare ScatterAndGather 協議自然序列化訓練：
- Server 每 round 只發送 train task 給一個 site（min_clients=3 但輪流）
- 實際上同一時間只有一個 site pod 使用 GPU
- 無需 NVIDIA device plugin 或 GPU slicing，RTX 3060 12GB VRAM 自然分時共用

---

## 關鍵技術決策

| 決策 | 原因 |
|------|------|
| `nvflare provision`（非 poc prepare）| poc prepare 產生 localhost 憑證，在 k8s 中 mTLS 驗證失敗 |
| server FQDN = `fl-server.flare-system.svc.cluster.local` | Kubernetes DNS 解析，憑證中的 CN 必須與此匹配 |
| meta.json deploy_map 用 `"server"`（非 FQDN）| NVFlare 硬編碼 `SERVER_SITE_NAME = "server"`，FQDN 只用於 TLS 連線，邏輯名稱必須是 `"server"` |
| `secure_train=true` | 官方推薦的 mTLS 驗證，無繞過 |
| `PersistentDataset`（非 CacheDataset）| NVFlare 每 round 建立新 Learner instance，CacheDataset 的 in-memory cache 會消失 |
| `/usr/lib/wsl` extraMount + LD_LIBRARY_PATH | WSL2 CUDA stubs (`libcuda.so.1`) 不在標準路徑，需手動掛載 |
| `privileged: true` | `/dev/dxg` (DirectX GPU bridge) 需要特權模式 |
