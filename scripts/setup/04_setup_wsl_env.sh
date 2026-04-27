#!/bin/bash
# 04_setup_wsl_env.sh
# 在 WSL Ubuntu-22.04 內安裝 nvflare + monai + PyTorch（GPU 版）
#
# 執行方式（從 Windows PowerShell）：
#   wsl -d Ubuntu-22.04 -e bash /mnt/e/claude/nvidia-medical-stack/scripts/setup/04_setup_wsl_env.sh
#
# 或進入 WSL 後：
#   bash /mnt/e/claude/nvidia-medical-stack/scripts/setup/04_setup_wsl_env.sh

set -e

PROJECT_ROOT="/mnt/e/claude/nvidia-medical-stack"
PYTHON_BIN="python3"

echo "============================================================"
echo "  WSL FL 環境安裝 (Ubuntu-22.04)"
echo "  目標: nvflare + monai + pytorch-cuda"
echo "============================================================"

# ── 系統套件 ──────────────────────────────────────────────────
echo ""
echo "=== Step 1: 安裝系統套件 ==="
sudo apt-get update -q
sudo apt-get install -y -q python3 python3-pip python3-venv \
    libglib2.0-0 libsm6 libxext6 libxrender-dev \
    git curl wget

# ── pip 升級 ──────────────────────────────────────────────────
echo ""
echo "=== Step 2: 升級 pip ==="
$PYTHON_BIN -m pip install --upgrade pip --quiet

# ── PyTorch (CUDA 12.6) ───────────────────────────────────────
echo ""
echo "=== Step 3: 安裝 PyTorch CUDA 12.6 ==="
$PYTHON_BIN -m pip install --break-system-packages \
    torch==2.6.0+cu126 torchvision==0.21.0+cu126 \
    --extra-index-url https://download.pytorch.org/whl/cu126 \
    --quiet

# ── NVFLARE + MONAI ───────────────────────────────────────────
echo ""
echo "=== Step 4: 安裝 nvflare + monai ==="
$PYTHON_BIN -m pip install --break-system-packages \
    nvflare==2.7.2 \
    monai==1.5.2 \
    nibabel==5.4.2 \
    simpleitk==2.5.3 \
    --quiet

# ── 驗證 ──────────────────────────────────────────────────────
echo ""
echo "=== Step 5: 驗證安裝 ==="
$PYTHON_BIN - <<'EOF'
import torch, monai, nvflare
print(f"PyTorch  : {torch.__version__}")
print(f"CUDA     : {torch.version.cuda}")
print(f"GPU OK   : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU      : {torch.cuda.get_device_name(0)}")
    props = torch.cuda.get_device_properties(0)
    print(f"VRAM     : {props.total_memory/1024**3:.1f} GB")
print(f"MONAI    : {monai.__version__}")
print(f"NVFlare  : {nvflare.__version__}")
EOF

# ── nvflare 加入 PATH ─────────────────────────────────────────
echo ""
echo "=== Step 6: 確認 nvflare CLI ==="
NVFLARE_PATH=$(python3 -m site --user-base)/bin
if [[ ":$PATH:" != *":$NVFLARE_PATH:"* ]]; then
    echo "export PATH=\"\$HOME/.local/bin:\$PATH\"" >> ~/.bashrc
    export PATH="$HOME/.local/bin:$PATH"
fi
nvflare version || python3 -m nvflare version || echo "nvflare 在 ~/.local/bin/nvflare"

echo ""
echo "============================================================"
echo "  ✅ WSL FL 環境安裝完成"
echo "  下一步：執行 FL simulator"
echo "    bash $PROJECT_ROOT/projects/fl-kind/scripts/run_simulator_wsl.sh"
echo "============================================================"
