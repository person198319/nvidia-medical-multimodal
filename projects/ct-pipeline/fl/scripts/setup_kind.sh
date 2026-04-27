#!/bin/bash
# Set up kind cluster + NVFLARE POC workspace for production-like FL demo.
#
# Prerequisites:
#   - kind installed (https://kind.sigs.k8s.io/)
#   - kubectl installed
#   - Docker with NVIDIA runtime
#   - conda activate monai && pip install nvflare==2.7.2
#
# Usage:
#   bash scripts/setup_kind.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
KIND_CONFIG="$PROJECT_ROOT/kind-config.yaml"
POC_WORKSPACE="/tmp/nvflare/poc/fl-ct-seg"

echo "============================================================"
echo "  FL-kind Setup: kind cluster + NVFLARE POC workspace"
echo "============================================================"

# ── Step 1: Create kind cluster ───────────────────────────────────────────────
echo ""
echo "[1/4] Creating kind cluster (fl-cluster)..."

if kind get clusters | grep -q "fl-cluster"; then
    echo "  Cluster already exists, skipping."
else
    kind create cluster --config "$KIND_CONFIG"
    echo "  Cluster created."
fi

kubectl cluster-info --context kind-fl-cluster

# ── Step 2: Build Docker image ────────────────────────────────────────────────
echo ""
echo "[2/4] Building flare-base Docker image..."

docker build -t flare-base:latest "$PROJECT_ROOT/docker/"
kind load docker-image flare-base:latest --name fl-cluster
echo "  Image loaded into cluster."

# ── Step 3: Generate NVFLARE POC workspace ────────────────────────────────────
echo ""
echo "[3/4] Generating NVFLARE POC workspace..."
echo "  Server hostname: fl-server.flare-system"

# nvflare poc prepare uses server hostname from -p (project YAML) or default
# We configure server_host to match the Kubernetes service DNS
mkdir -p /tmp/nvflare/poc

# Generate POC with 3 clients
nvflare poc prepare \
    --n_clients 3 \
    --poc_workspace "$POC_WORKSPACE"

# Patch server address in all client startup scripts to use K8s DNS
echo "  Patching client configs to use fl-server.flare-system..."
for site_dir in "$POC_WORKSPACE/prod_00"/site-*/startup/; do
    if [ -f "${site_dir}fed_client.json" ]; then
        sed -i 's/"server_host": *"[^"]*"/"server_host": "fl-server.flare-system"/g' \
            "${site_dir}fed_client.json"
    fi
done
echo "  Workspace ready at: $POC_WORKSPACE"

# ── Step 4: Deploy K8s manifests ──────────────────────────────────────────────
echo ""
echo "[4/4] Deploying FLARE server and clients to kind cluster..."

kubectl apply -f "$PROJECT_ROOT/k8s/namespace.yaml"
kubectl apply -f "$PROJECT_ROOT/k8s/fl-server.yaml"
kubectl apply -f "$PROJECT_ROOT/k8s/fl-clients.yaml"

echo ""
echo "  Waiting for pods to start..."
kubectl rollout status deployment/fl-server -n flare-system --timeout=120s
kubectl rollout status deployment/fl-site-1 -n flare-sites --timeout=120s
kubectl rollout status deployment/fl-site-2 -n flare-sites --timeout=120s
kubectl rollout status deployment/fl-site-3 -n flare-sites --timeout=120s

echo ""
echo "============================================================"
echo "  Setup complete."
echo ""
echo "  Submit a job:"
echo "    bash scripts/submit_job.sh"
echo ""
echo "  Check logs:"
echo "    kubectl logs -n flare-system deployment/fl-server -f"
echo "    kubectl logs -n flare-sites deployment/fl-site-1 -f"
echo ""
echo "  Tear down:"
echo "    kind delete cluster --name fl-cluster"
echo "============================================================"
