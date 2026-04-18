# env_check.ps1
# NVIDIA Medical AI - Development Environment Check
# Usage: powershell -ExecutionPolicy Bypass -File .\env_check.ps1

$divider = "=" * 60

function Write-Section($title) {
    Write-Host ""
    Write-Host $divider -ForegroundColor Cyan
    Write-Host "  $title" -ForegroundColor Cyan
    Write-Host $divider -ForegroundColor Cyan
}

function Write-Ok($msg)   { Write-Host "  [OK]  $msg" -ForegroundColor Green }
function Write-Warn($msg) { Write-Host "  [!!]  $msg" -ForegroundColor Yellow }
function Write-Fail($msg) { Write-Host "  [XX]  $msg" -ForegroundColor Red }
function Write-Info($msg) { Write-Host "        $msg" -ForegroundColor White }

# ------------------------------------------------------
# 1. NVIDIA GPU Name and VRAM
# ------------------------------------------------------
Write-Section "NVIDIA GPU"

$nvidiaSmi = Get-Command "nvidia-smi" -ErrorAction SilentlyContinue
if ($nvidiaSmi) {
    try {
        $gpuInfo = nvidia-smi --query-gpu=name,memory.total,memory.free,temperature.gpu,utilization.gpu `
                              --format=csv,noheader,nounits 2>&1
        if ($LASTEXITCODE -eq 0) {
            $gpuInfo -split "`n" | Where-Object { $_.Trim() -ne "" } | ForEach-Object {
                $parts = $_ -split ","
                if ($parts.Count -ge 5) {
                    $name  = $parts[0].Trim()
                    $total = [math]::Round([int]$parts[1].Trim() / 1024, 1)
                    $free  = [math]::Round([int]$parts[2].Trim() / 1024, 1)
                    $temp  = $parts[3].Trim()
                    $util  = $parts[4].Trim()
                    Write-Ok "GPU: $name"
                    Write-Info "VRAM Total: ${total} GB  Free: ${free} GB"
                    Write-Info "Temp: ${temp}C  Utilization: ${util}%"
                }
            }
        } else {
            Write-Warn "nvidia-smi returned non-zero exit code"
        }
    } catch {
        Write-Fail "nvidia-smi error: $_"
    }
} else {
    Write-Fail "nvidia-smi not found - please install NVIDIA driver"
}

# ------------------------------------------------------
# 2. Driver Version and CUDA Version
# ------------------------------------------------------
Write-Section "Driver and CUDA Version"

if ($nvidiaSmi) {
    try {
        $driverVer = nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>&1 |
                     Select-Object -First 1
        Write-Ok "NVIDIA Driver: $($driverVer.Trim())"

        $cudaLine = nvidia-smi 2>&1 | Select-String "CUDA Version"
        if ($cudaLine) {
            $cudaVer = ($cudaLine -replace ".*CUDA Version:\s*", "").Trim().Split(" ")[0]
            Write-Ok "CUDA (driver-reported): $cudaVer"
        }
    } catch {
        Write-Warn "Could not retrieve driver or CUDA version"
    }
}

$nvcc = Get-Command "nvcc" -ErrorAction SilentlyContinue
if ($nvcc) {
    $nvccLine = (nvcc --version 2>&1 | Select-String "release").ToString().Trim()
    Write-Ok "CUDA Toolkit (nvcc): $nvccLine"
} else {
    Write-Warn "nvcc not found - CUDA Toolkit may not be installed or not in PATH"
}

# ------------------------------------------------------
# 3. Python Version and Path
# ------------------------------------------------------
Write-Section "Python Environment"

$python = Get-Command "python" -ErrorAction SilentlyContinue
if ($python) {
    $pyVer  = (python --version 2>&1).ToString().Trim()
    $pyPath = $python.Source
    Write-Ok "$pyVer"
    Write-Info "Path: $pyPath"

    if ($env:VIRTUAL_ENV) {
        Write-Ok "Virtual env (venv): $env:VIRTUAL_ENV"
    } elseif ($env:CONDA_DEFAULT_ENV) {
        Write-Ok "Conda env: $env:CONDA_DEFAULT_ENV"
    } else {
        Write-Warn "No virtual environment detected (venv or conda recommended)"
    }
} else {
    Write-Fail "Python not found - please install Python and add to PATH"
}

# ------------------------------------------------------
# 4. Installed ML/AI Packages
# ------------------------------------------------------
Write-Section "ML/AI Packages (installed only)"

$targetPackages = @(
    "torch", "torchvision", "torchaudio",
    "monai",
    "tensorrt", "nvidia-tensorrt", "torch-tensorrt",
    "numpy", "pandas",
    "SimpleITK", "nibabel", "pydicom",
    "onnx", "onnxruntime", "onnxruntime-gpu",
    "tritongrpcclient"
)

if ($python) {
    try {
        $pipList = python -m pip list --format=columns 2>&1
        $found = @()
        foreach ($pkg in $targetPackages) {
            $escaped = [regex]::Escape($pkg)
            $match = $pipList | Where-Object { $_ -match "(?i)^$escaped\s" }
            if ($match) { $found += $match.Trim() }
        }

        if ($found.Count -gt 0) {
            $found | ForEach-Object { Write-Ok $_ }
        } else {
            Write-Warn "No ML/AI packages found"
        }

        # PyTorch CUDA check
        $torchMatch = $pipList | Where-Object { $_ -match "(?i)^torch\s" }
        if ($torchMatch) {
            Write-Host ""
            Write-Info "PyTorch CUDA status:"
            $cudaAvail = python -c "import torch; print('torch.cuda.is_available():', torch.cuda.is_available())" 2>&1
            $cudaVer   = python -c "import torch; print('torch.version.cuda:', torch.version.cuda)" 2>&1
            Write-Info "  $cudaAvail"
            Write-Info "  $cudaVer"
        }
    } catch {
        Write-Warn "pip list failed: $_"
    }
} else {
    Write-Warn "Skipped - Python not available"
}

# ------------------------------------------------------
# 5. Docker Availability and GPU Access
# ------------------------------------------------------
Write-Section "Docker Environment"

$docker = Get-Command "docker" -ErrorAction SilentlyContinue
if ($docker) {
    try {
        $dockerVer = (docker version --format "{{.Server.Version}}" 2>&1).Trim()
        if ($LASTEXITCODE -eq 0) {
            Write-Ok "Docker Engine: $dockerVer"

            Write-Info "Testing GPU container access (docker run --gpus all)..."
            $gpuTest = docker run --rm --gpus all --pull never `
                       nvidia/cuda:12.0.0-base-ubuntu22.04 nvidia-smi 2>&1
            if ($LASTEXITCODE -eq 0) {
                Write-Ok "GPU container access: OK"
                $gpuLine = $gpuTest | Select-String "NVIDIA" | Select-Object -First 1
                if ($gpuLine) { Write-Info $gpuLine.ToString().Trim() }
            } else {
                Write-Warn "GPU container access failed - NVIDIA Container Toolkit may not be installed"
            }
        } else {
            Write-Warn "Docker daemon not running - please start Docker Desktop"
        }
    } catch {
        Write-Warn "Docker check error: $_"
    }
} else {
    Write-Fail "Docker not found - please install Docker Desktop for Windows"
}

# ------------------------------------------------------
Write-Host ""
Write-Host $divider -ForegroundColor Cyan
Write-Host "  Check complete: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -ForegroundColor Cyan
Write-Host $divider -ForegroundColor Cyan
Write-Host ""
