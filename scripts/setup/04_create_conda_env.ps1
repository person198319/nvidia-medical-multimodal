# 04_create_conda_env.ps1
# 建立 monai conda 環境（PyTorch CUDA 12.6 + MONAI + TensorRT 10）
# 執行方式（在 conda 已初始化的 PowerShell 中）：
#   .\scripts\setup\04_create_conda_env.ps1

$condaExe = "E:\anaconda3\Scripts\conda.exe"
$projectRoot = "E:\claude\nvidia-medical-ai"

Write-Host "=== 建立 monai 環境 ===" -ForegroundColor Cyan
Write-Host "這個步驟會安裝 PyTorch (CUDA 12.6)、MONAI、TensorRT 10..."
Write-Host "預計時間：10-20 分鐘（視網路速度）"

# 若已存在先移除
$envExists = & $condaExe env list | Select-String "^monai"
if ($envExists) {
    Write-Host "`n已存在 monai 環境，先移除..." -ForegroundColor Yellow
    & $condaExe env remove -n monai -y
}

# 建立環境
& $condaExe env create -f "$projectRoot\environment.yml"

if ($LASTEXITCODE -eq 0) {
    Write-Host "`n✅ monai 環境建立成功" -ForegroundColor Green
} else {
    Write-Host "`n❌ 環境建立失敗，請檢查錯誤訊息" -ForegroundColor Red
    exit 1
}

Write-Host "`n=== 驗證安裝 ===" -ForegroundColor Cyan
& $condaExe run -n monai --no-capture-output python -c "
import torch, monai, tensorrt
print(f'PyTorch  : {torch.__version__}')
print(f'CUDA     : {torch.version.cuda}')
print(f'GPU      : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')
print(f'VRAM     : {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB' if torch.cuda.is_available() else '')
print(f'MONAI    : {monai.__version__}')
print(f'TensorRT : {tensorrt.__version__}')
"

Write-Host "`n=== 下一步 ===" -ForegroundColor Cyan
Write-Host "執行環境驗證：" -ForegroundColor Yellow
Write-Host "  conda activate monai"
Write-Host "  python scripts/env_check/check_env.py"
