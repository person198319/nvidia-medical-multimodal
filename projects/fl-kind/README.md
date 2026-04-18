# FL-kind — Federated Learning with NVIDIA FLARE + kind

Simulate multi-hospital federated learning for CT liver/tumor segmentation,
using NVIDIA FLARE 2.7 on a local kind (Kubernetes-in-Docker) cluster.

**Why federated learning in healthcare?**  
Hospitals cannot share raw patient data across institutions.
FL trains a shared model without any site sending its images to a central server —
only model weight updates are exchanged.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│  kind cluster (4 nodes: 1 control-plane + 3 workers)    │
│                                                         │
│  flare-system namespace                                 │
│  ┌──────────────────────┐                               │
│  │  FL Server (FedAvg)  │  ← aggregates weight diffs   │
│  │  fl-server.flare-    │                               │
│  │  system (K8s DNS)    │                               │
│  └──────────┬───────────┘                               │
│             │  gRPC (port 8002)                         │
│  flare-sites namespace                                  │
│  ┌──────────┴────────────────────────────┐              │
│  │  site-1         site-2        site-3  │              │
│  │  Hospital A     Hospital B    Hospital C             │
│  │  ~35 cases      ~35 cases     ~35 cases              │
│  │  local train    local train   local train            │
│  └───────────────────────────────────────┘              │
└─────────────────────────────────────────────────────────┘
```

**FL Algorithm**: FedAvg (ScatterAndGather)
- 10 rounds × 2 local epochs per round
- 3 sites, minimum 3 required per round
- Aggregation: weighted by number of local samples

**Model**: SegResNet (MONAI) — same architecture as centralized Run 2

---

## Quick Start (Simulator — no Kubernetes required)

The simulator runs all sites in a single process. Fastest way to validate FL training.

```bash
# 1. Activate environment
conda activate monai
pip install nvflare==2.7.2   # if not already installed

# 2. Prepare data splits (Task03_Liver → 3 sites)
python scripts/prepare_data_splits.py

# 3. Run FL simulation
bash scripts/run_simulator.sh

# 4. Compare FL vs centralized results
python scripts/compare_results.py
# → results/fl_vs_centralized.png
```

---

## Full Deployment (kind cluster)

For a production-like demo with real Kubernetes networking.

### Prerequisites

- Docker with NVIDIA runtime
- [kind](https://kind.sigs.k8s.io/) v0.20+
- kubectl
- `conda activate monai` with nvflare==2.7.2

### Setup & Run

```bash
# 1. Data splits
python scripts/prepare_data_splits.py

# 2. Create cluster, build image, deploy FLARE
bash scripts/setup_kind.sh

# 3. Submit training job
bash scripts/submit_job.sh

# 4. Monitor
kubectl logs -n flare-system deployment/fl-server -f
kubectl logs -n flare-sites deployment/fl-site-1 -f

# 5. Results
python scripts/compare_results.py

# 6. Tear down
kind delete cluster --name fl-cluster
```

---

## Expected Results

| Metric | Centralized (Run 2) | FL (10 rounds) | Gap |
|--------|---------------------|----------------|-----|
| Mean Dice | 0.6690 | ~0.635 | ~-0.034 |
| Liver Dice | 0.9116 | ~0.884 | ~-0.028 |
| Tumor Dice | 0.4265 | ~0.392 | ~-0.034 |

**Expected FL gap ~3-5%** due to:
- Non-IID data: each site has only ~35 cases vs 105 centralized
- Communication overhead: 2 local epochs per round (vs 50 epochs centralized)

---

## File Structure

```
fl-kind/
├── README.md
├── kind-config.yaml                    # kind cluster (1 server + 3 client workers)
├── docker/
│   └── Dockerfile.base                # python:3.11-slim + nvflare==2.7.2
├── k8s/
│   ├── namespace.yaml                 # flare-system + flare-sites
│   ├── fl-server.yaml                 # FLARE server Deployment + Service
│   └── fl-clients.yaml               # site-1/2/3 Deployments (K8s DNS, no hardcoded IP)
├── jobs/
│   └── ct_seg_fedavg/
│       ├── meta.json                  # deploy_map: all sites
│       └── app/
│           ├── config/
│           │   ├── config_fed_server.json   # FedAvg (ScatterAndGather, 10 rounds)
│           │   └── config_fed_client.json   # LearnerExecutor → SegLearner
│           └── custom/
│               ├── seg_learner.py           # MONAI SegResNet Learner (train/validate)
│               └── data_utils.py            # Site data split loader
└── scripts/
    ├── prepare_data_splits.py         # Task03_Liver → 3 site JSON splits
    ├── run_simulator.sh               # nvflare simulator (quick demo)
    ├── setup_kind.sh                  # kind cluster + POC workspace setup
    ├── submit_job.sh                  # Submit job via nvflare admin
    └── compare_results.py            # FL vs centralized comparison plot
```

---

## Key Design Decisions

**Why kind over real multi-node?**  
Single workstation demo that accurately reflects the network topology and
Kubernetes manifests needed for a real multi-hospital deployment.

**Why FedAvg over FedProx/SCAFFOLD?**  
FedAvg is the industry standard baseline. After establishing FL vs centralized
gap with FedAvg, more advanced algorithms (FedProx for non-IID, SCAFFOLD
for client drift) can be layered in as extensions.

**Why simulator first?**  
`nvflare simulator` executes the exact same job code with real FLARE
orchestration, just without Docker/Kubernetes overhead. Validate algorithm
correctness before committing to full cluster setup.

**Non-IID data split**  
Cases are assigned sequentially after shuffling with fixed seed (42),
simulating the realistic scenario where different hospitals have different
patient populations rather than identically distributed data.

---

## Notes

- `num_workers=0` in all DataLoaders (Windows multiprocessing + MONAI Spacingd conflict)
- AMP disabled (Pascal SM 6.1 instability — set automatically in SegLearner)
- TensorRT not used (Pascal SM 6.1 not supported by TRT 9+)
- `init_filters=8` (reduced from standard 16) to fit 3 concurrent sites in 11 GB VRAM
