# Federated Learning 平台選型：kind 部署詳解

## 為何不用 Docker Compose？

最直覺的問題：「3 個 client + 1 個 server，直接用 `docker-compose.yml` 不就好了？」

### Docker Compose 的根本限制

| 維度 | Docker Compose | Kubernetes（kind） |
|------|---------------|-------------------|
| **網路模型** | 所有 container 在同一個 bridge network，彼此可直接連線 | 可設定 NetworkPolicy，限制 site-1 不能直連 site-2，只能透過 server 通訊 |
| **節點概念** | 無。所有 container 跑在同一個 Docker daemon | 有 node 概念，每個 site 排程到獨立 worker node |
| **資源隔離** | `mem_limit` / `cpus` 設定為建議值，不強制執行 | `requests` / `limits` 由 kubelet 強制，OOM 直接 kill pod |
| **身份隔離** | container 共用 host network stack，無 RBAC | 每個 pod 有獨立 ServiceAccount，可設定 RBAC 限制 API 存取 |
| **健康管理** | `restart: always`，只能重啟，無法做 readiness / liveness probe | Readiness probe 控制流量切換，liveness probe 自動重啟不健康 pod |
| **Volume 綁定** | `volumes:` 直接掛 host 路徑，所有 container 可看到相同路徑 | `hostPath` 可透過 node label 綁定，site-1 node 只掛 site-1 的資料 |
| **擴展性** | 手動複製 `service` 區塊，無法 scale to 100 sites | `Deployment` replicas 或 StatefulSet，一行指令擴展 |
| **生產對齊** | 無法直接對應 GKE / EKS 生產部署 | YAML 幾乎可直接遷移至雲端 K8s 叢集 |

### 聯邦學習的關鍵需求：data silo 隔離

真實的 FL 場景是「醫院 A 的資料完全在醫院 A 的防火牆內，絕不外流」。
Docker Compose 的 bridge network 讓所有 container 共處一個 L2 廣播域：

```
# Docker Compose：site-2 可以直接 curl site-1 的資料 API（不合理）
site-1 ←──────────── site-2
   ↑                    ↑
   └────── server ───────┘
         (同一 network)

# Kubernetes + NetworkPolicy：只允許 site → server 的方向
site-1 ──→ server  ✅
site-2 ──→ server  ✅
site-1 ──→ site-2  ❌ (NetworkPolicy 封鎖)
```

### 實際踩到的 Compose 限制

在評估階段用 `docker-compose.yml` 做初步測試時，遇到：

1. **NVFLARE admin console 無法區分 site**：所有 container 的 hostname 由 Compose 自動產生，NVFlare provision 需要固定的 FQDN，Compose 的 DNS 行為與 K8s service DNS（`fl-server.flare-system.svc.cluster.local`）不同
2. **無法模擬節點故障**：`docker stop site-2` 會直接終止 container，沒有 K8s 的 graceful termination 與 pod eviction 語義
3. **資料路徑無法按 site 分離**：Compose 的 volume bind 是 container 層級，無法做到「site-1 node 只能看到 site-1 的資料分割」

### 結論

Docker Compose 適合快速驗證 NVFlare 能否跑起來（smoke test），但無法模擬聯邦學習的核心屬性：**去中心化的 data silo 隔離**。kind 在單機上以最低成本提供了完整的 K8s 語義，同時保留向雲端遷移的路徑（YAML 相容 GKE / AKS）。

---

## 為何需要 Kubernetes？

NVFLARE 原生支援 K8s 部署，讓每個聯邦學習 client 在獨立的 Pod 中運行，
彼此之間透過 Kubernetes network policy 隔離，模擬真實 data silo 環境：

- 各 site（醫院）的訓練資料不離開所在 Pod
- 模型聚合在 server Pod 中進行，不接觸原始資料
- 每個 client 有獨立的資源限制（CPU / Memory / GPU quota）

---

## Kubernetes 發行版比較

| 特性 | Vanilla K8s | K3S | minikube | **kind** | Docker Desktop K8s |
|------|------------|-----|----------|----------|--------------------|
| **定位** | 生產叢集 | 輕量邊緣 / IoT | 本機開發 | **CI / 本機測試** | 桌面開發 |
| **安裝複雜度** | 高（kubeadm） | 低 | 低 | **極低**（1 指令） | 極低 |
| **多節點模擬** | ✅ | ✅ | ❌ 單節點 | ✅ | ❌ 單節點 |
| **節點隔離** | 實體 / VM | 實體 / VM | VM（HyperKit） | **Docker container** | 同上 |
| **資源消耗** | 高 | 低 | 中（需 VM） | **低（純 container）** | 中 |
| **GPU 支援** | ✅ device plugin | ✅ | ✅（部分） | ✅（WSL2 /dev/dxg） | 有限 |
| **FL client 隔離** | ✅ 完整 | ✅ | ❌ | ✅ | ❌ |
| **CI/CD 友善** | ❌ 太重 | ✅ | ✅ | ✅ **最輕量** | ❌ |
| **Windows / WSL2** | ❌ 複雜 | ✅（WSL） | ✅ | ✅ **最簡單** | ✅ |
| **重建速度** | 慢（分鐘級） | 中 | 慢（VM 啟動） | **快（30 秒）** | 慢 |
| **代表性使用情境** | GKE / EKS / AKS | Edge / RPi | 開發者筆電 | **FL 模擬、CI** | 桌面測試 |

### 各方案淘汰原因

| 方案 | 淘汰原因 |
|------|---------|
| Vanilla K8s | 需要多台實體機或 VM；本機單機無法真正多節點 |
| K3S | WSL2 上安裝需額外設定 systemd；適合 edge 但非 FL 研究首選 |
| minikube | 只有單一節點，無法模擬 site-1 / site-2 / site-3 各自隔離 |
| Docker Desktop K8s | 同 minikube，單節點；且不支援自訂 node label（FL 節點選擇器需求） |

### 選用 kind 的理由

1. **真正的多節點隔離**：kind 用 Docker container 模擬每個 K8s 節點，可設定 1 server + 3 client worker 節點，各有獨立 network namespace
2. **最快重建**：`kind delete cluster && kind create cluster` 約 30 秒，除錯循環極快
3. **WSL2 GPU 直通**：透過 `/dev/dxg` 掛載，三個 client pod 共用 RTX 3060 無需特殊驅動
4. **節點選擇器支援**：可對每個 node 打 label（`role: fl-server`、`site: site-1`），讓 pod 精確排程到對應節點
5. **hostPath volume**：直接掛載 WSL2 host 上的 workspace / data 目錄，避免 PVC 複雜設定
6. **可重現性**：純 YAML + `kind-config.yaml`，版本控制友善

---

## 叢集架構

```
kind cluster: fl-cluster
│
├── fl-server-node        (role: fl-server)
│   └── Namespace: flare-system
│       └── Pod: fl-server   → NVFlare Aggregation Server
│                              Port 8002 (FL), 8003 (Admin)
│
├── fl-site1-node         (site: site-1)
│   └── Namespace: flare-sites
│       └── Pod: fl-site-1   → NVFlare Client (site-1)
│                              GPU: /dev/dxg (WSL2 DX12)
│
├── fl-site2-node         (site: site-2)
│   └── Namespace: flare-sites
│       └── Pod: fl-site-2   → NVFlare Client (site-2)
│
└── fl-site3-node         (site: site-3)
    └── Namespace: flare-sites
        └── Pod: fl-site-3   → NVFlare Client (site-3)
```

### Volume 掛載對應

| Host 路徑（WSL2） | Pod 掛載點 | 說明 |
|------------------|-----------|------|
| `/workspace/server` | `/workspace/server` | NVFlare server startup kit |
| `/workspace/site-N` | `/workspace/site-N` | NVFlare client-N startup kit |
| `/mnt/e/claude/nvidia-medical-stack/data` → `/data` | `/data` | Task03_Liver NIfTI（唯讀） |
| `/fl_cache/site-N` | `/fl_cache/site-N` | PersistentDataset cache（可讀寫） |
| `/usr/lib/wsl` | `/usr/lib/wsl` | WSL2 GPU 函式庫 |
| `/dev/dxg` | `/dev/dxg` | DirectX GPU device（WSL2 GPU 直通） |

---

## 部署步驟

### 前置需求

```bash
# Windows PowerShell（以系統管理員執行）
# 1. 安裝 kind
curl.exe -Lo kind.exe https://kind.sigs.k8s.io/dl/v0.27.0/kind-windows-amd64
Move-Item kind.exe C:\Windows\System32\

# 2. 確認 Docker Desktop 與 WSL2 已啟動
docker info

# 3. 確認 kubectl
kubectl version --client
```

### Step 1：建立 kind 叢集

```yaml
# k8s/kind-config.yaml
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
nodes:
  - role: control-plane          # K8s API server（不跑 FL workload）
  - role: worker
    labels:
      role: fl-server
    extraMounts:
      - hostPath: /workspace/server
        containerPath: /workspace/server
  - role: worker
    labels:
      site: site-1
    extraMounts:
      - hostPath: /workspace/site-1
        containerPath: /workspace/site-1
      - hostPath: /mnt/e/claude/nvidia-medical-stack/data
        containerPath: /data
      - hostPath: /fl_cache/site-1
        containerPath: /fl_cache/site-1
  - role: worker
    labels:
      site: site-2
    extraMounts:
      - hostPath: /workspace/site-2
        containerPath: /workspace/site-2
      - hostPath: /mnt/e/claude/nvidia-medical-stack/data
        containerPath: /data
      - hostPath: /fl_cache/site-2
        containerPath: /fl_cache/site-2
  - role: worker
    labels:
      site: site-3
    extraMounts:
      - hostPath: /workspace/site-3
        containerPath: /workspace/site-3
      - hostPath: /mnt/e/claude/nvidia-medical-stack/data
        containerPath: /data
      - hostPath: /fl_cache/site-3
        containerPath: /fl_cache/site-3
```

```bash
# 在 WSL2 執行
kind create cluster --name fl-cluster --config k8s/kind-config.yaml
```

### Step 2：載入 Docker image

```bash
# 在 WSL2 執行
# 先建立 image（包含 NVFLARE + MONAI + PyTorch）
docker build -t flare-fl:latest -f Dockerfile.train .

# 載入至 kind cluster（kind 用自己的 containerd，不共用 Docker daemon image）
kind load docker-image flare-fl:latest --name fl-cluster
```

### Step 3：建立 Namespace 與部署

```bash
kubectl apply -f k8s/namespace.yaml    # 建立 flare-system, flare-sites
kubectl apply -f k8s/fl-server.yaml   # 部署 NVFlare server
kubectl apply -f k8s/fl-clients.yaml  # 部署 site-1, site-2, site-3
```

### Step 4：確認 pods 正常運行

```bash
kubectl get pods -n flare-system
kubectl get pods -n flare-sites

# 確認 server log 出現 "New client site-X joined" 再提交 job
kubectl logs -n flare-system deploy/fl-server -f
```

### Step 5：提交 FL Job

```bash
# 複製 job 至 server pod
SERVER_POD=$(kubectl get pod -n flare-system -l app=fl-server -o jsonpath='{.items[0].metadata.name}')

wsl -e bash -c "kubectl cp '/mnt/e/claude/fl-kind/jobs' \
  'flare-system/${SERVER_POD}:/tmp/fl_jobs'"

# 從 pod 內提交（admin API 需在 pod 內才能解析 FQDN）
kubectl exec -n flare-system ${SERVER_POD} -- python3 -c "
from nvflare.fuel.flare_api.flare_api import new_secure_session
sess = new_secure_session('admin@nvidia.com', '/tmp/admin_kit', timeout=30.0)
job_id = sess.submit_job('/tmp/fl_jobs/ct_seg_strat_a')
print(f'Job submitted: {job_id}')
sess.close()
"
```

---

## 常見問題排除

| 症狀 | 原因 | 解法 |
|------|------|------|
| `connectex: No connection could be made` | cluster 重啟後 kubeconfig port 過期 | `kind export kubeconfig --name fl-cluster` |
| pod OOMKilled (exit 137) | fl-server memory limit 不足（預設 1Gi） | 提高 limit 至 4Gi，`kubectl apply -f fl-server.yaml` |
| job list 回傳 [] | server pod crash 後重啟，job 記錄消失 | 先查 `kubectl describe pod ... \| grep exitCode`，再重提交 |
| client 未 re-register | pod 重啟後立刻提交 job | 等 15-30 秒，確認 server log 出現 "joined" |
| `InvalidJobDefinition: Missing server site` | deploy_map 使用 FQDN 而非 "server" | meta.json 固定用 `"server"` |
| `No module named 'custom'` | NVFlare 把 custom/ 加入 PYTHONPATH，不是其父目錄 | config 中的 path 去掉 `custom.` 前綴 |

---

## 資源規格（RTX 3060 12GB 單機）

| Pod | CPU request | CPU limit | Memory request | Memory limit | GPU |
|-----|------------|-----------|----------------|-------------|-----|
| fl-server | 500m | 2 | 2Gi | 4Gi | ❌ |
| fl-site-1/2/3 | 1 | 2 | 4Gi | 8Gi | ✅ 共用 /dev/dxg |

三個 client pod 透過 WSL2 `/dev/dxg` 共用 RTX 3060，依序使用 GPU（FL 訓練為串行）。

---

## 叢集管理

```bash
# 查看叢集狀態
kind get clusters
kubectl get nodes

# 刪除叢集（完全清除）
kind delete cluster --name fl-cluster

# 重建（約 30 秒）
kind create cluster --name fl-cluster --config k8s/kind-config.yaml
kind load docker-image flare-fl:latest --name fl-cluster
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/fl-server.yaml
kubectl apply -f k8s/fl-clients.yaml
```
