# Docker Compose vs Kubernetes 選型指南

## 核心選型框架

「單點 vs 多點」是必要條件，但不是充分條件。真正的選擇軸有兩個維度：

```
                    需要強制隔離？
                   （NetworkPolicy、RBAC、
                    data silo enforcement）
                         │
              NO          │          YES
         ┌───────────────┤───────────────────┐
         │               │                   │
單點服務  │  Docker        │   kind / K8s      │  單點 + 隔離
         │  Compose  ✅   │   （FL 場景）  ✅  │
         │               │                   │
多點服務  │  Docker        │   K8s             │  多點 + 隔離
         │  Compose  ❌   │   （GKE/AKS）  ✅  │
         └───────────────┴───────────────────┘
                   節點數量
               （單點  ←────→  多點）
```

---

## 為什麼只有「節點數」不夠？

### 反例 1：多容器 × 單節點 × 不需隔離
- Docker Compose 可以在一台機器上跑 10 個容器
- Compose 完全夠用，K8s 是 over-engineering

### 反例 2：單容器 × 多節點 × 需要調度
- 只有 1 個 Triton instance，但需要決定排程到哪台 GPU 機器
- 需要 K8s scheduler，Compose 做不到

### 反例 3：多容器 × 多節點 × 需要強制隔離（FL）
- Compose 也能把 3 個 client container 跑起來
- 但 Compose 的網路是「advisory」：site-1 理論上可以直連 site-2
- K8s NetworkPolicy 是「enforced」：OS / kernel 層封包過濾，不是應用層的君子協定

---

## 兩個工具的本質差異

| 維度 | Docker Compose | Kubernetes |
|------|---------------|------------|
| **管理單位** | 一台 host 上的 containers | 一個 cluster 裡的 nodes（hosts） |
| **隔離語義** | 建議性（你不去連就沒事） | 強制性（NetworkPolicy 在 kernel 層封包過濾） |
| **排程** | 無（你指定在哪跑就在哪跑） | scheduler 自動決定（node affinity、資源） |
| **故障處理** | restart policy（重啟） | liveness probe + pod eviction + 重新排程到別的 node |
| **擴展** | 手動改 replicas 再 up | HPA 自動根據 CPU/GPU 使用率擴縮 |

---

## 一句話總結

> **Docker Compose 管理「一台機器內的服務組合」；K8s 管理「一群機器，讓它們看起來像一台」。**
>
> 選 K8s 的真正觸發點不是「我有多個容器」，而是：
> - **需要跨機器排程**，或
> - **需要強制網路隔離語義**
>
> 兩者滿足其一就該考慮 K8s。

---

## 套回本專案的三個場景

| 場景 | 節點 | 隔離需求 | 選擇 | 原因 |
|------|------|---------|------|------|
| Triton 推論（聯合醫院單機） | 單點 | 無 | **Docker Compose** | 夠用，維運簡單 |
| NVFLARE FL 模擬 | 多點（容器模擬） | **強制** data silo | **kind** | 需要 NetworkPolicy 隔離語義 |
| Triton 推論（多 GPU 伺服器） | 多點 | 中等 | **K8s** | 需要跨 node 排程與 auto-scaling |

---

## 附：Triton 推論服務的具體選型條件

| 條件 | 選 Docker Compose | 選 K8s |
|------|------------------|--------|
| 部署規模 | 1 台 GPU 伺服器 | 多台 GPU 伺服器 |
| 並發需求 | 低（單醫院內部） | 高（跨科別、多病房同時請求） |
| 可用性需求 | 允許短暫停機 | 需要 rolling update、zero downtime |
| Auto-scaling | 不需要 | 需要（根據請求量動態擴縮 GPU pod） |
| 多模型管理 | 5 個以下，手動管理 | 數十個模型，需 CI/CD 自動部署 |
| 運維能力 | 熟悉 Docker 即可 | 需要 K8s 維運團隊 |

---

## 附：FL 訓練 vs 推論服務的角色分工

```
訓練階段（kind / K8s）               推論階段（Docker Compose）
──────────────────────               ──────────────────────────
醫院 A site-1 pod  ──┐               訓練完成的模型
醫院 B site-2 pod  ──┤ FedAvg  ──►  best.pth
醫院 C site-3 pod  ──┘ (NVFLARE)     │
                                      ↓ export
                                  ONNX / TRT engine
                                      │
                                      ↓ docker compose up
                                  Triton Server（5 backend）
                                      │
                                  醫師工作站 / PACS 呼叫
```

- **kind**：訓練期間模擬分散式隔離，訓練完即可 `kind delete cluster`
- **Docker Compose**：長期在醫院伺服器提供推論服務

同一個 Triton image、同樣的 port（8000-8002），但生命週期與目的完全不同。
「Compose 不適合 FL」是針對**訓練模擬**，不是否定 Compose 用於**推論服務**。

---

## 附：Docker Compose 為何不適合 FL 模擬

NVFLARE FL 的核心是模擬「各醫院資料不出院」的 data silo 隔離。

```
# Docker Compose：site-2 可直接連 site-1（不符合 FL 隔離要求）
site-1 ←──────────── site-2
   ↑                    ↑
   └────── server ───────┘
         （同一 bridge network）

# Kubernetes + NetworkPolicy：只允許 site → server 方向
site-1 ──→ server  ✅
site-2 ──→ server  ✅
site-1 ──→ site-2  ❌（NetworkPolicy 封鎖）
```

Compose 的 `mem_limit` / `cpus` 為建議值，不強制執行；K8s 的 `requests` / `limits` 由 kubelet 強制，超出即 OOMKill。

---

## 延伸閱讀

- [`kind_deployment.md`](kind_deployment.md) — kind 部署詳解、K8s 發行版比較、完整部署步驟
- [`inference/docker-compose.yml`](../projects/ct-segmentation/inference/docker-compose.yml) — Triton 推論服務啟動設定
