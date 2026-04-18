# 02_install_docker.ps1
# 下載並安裝 Docker Desktop，資料目錄設在 E:\docker-data
# 執行方式（以系統管理員身分開啟 PowerShell）：
#   .\scripts\setup\02_install_docker.ps1
#
# 注意：安裝完成後需重新開機一次。

$installerUrl = "https://desktop.docker.com/win/main/amd64/Docker%20Desktop%20Installer.exe"
$installerPath = "$env:TEMP\DockerDesktopInstaller.exe"
$dockerDataDir = "E:\docker-data"
$dockerInstallDir = "E:\Docker"

Write-Host "=== 下載 Docker Desktop ===" -ForegroundColor Cyan
if (-not (Test-Path $installerPath)) {
    Write-Host "下載中（約 500 MB）..."
    Invoke-WebRequest -Uri $installerUrl -OutFile $installerPath -UseBasicParsing
    Write-Host "下載完成"
} else {
    Write-Host "已存在，跳過下載"
}

Write-Host "`n=== 安裝 Docker Desktop → $dockerInstallDir ===" -ForegroundColor Cyan
# --installation-dir 指定安裝目錄
# --wsl-default-data-root 指定 WSL 資料目錄
Start-Process -FilePath $installerPath `
    -ArgumentList "install --quiet --accept-license --installation-dir=`"$dockerInstallDir`" --wsl-default-data-root=`"$dockerDataDir`" --backend=wsl-2" `
    -Wait -NoNewWindow

Write-Host "`n=== 設定 Docker data-root → E:\docker-data ===" -ForegroundColor Cyan
# daemon.json 設定（Docker Desktop 通常使用 settings.json，但也支援 daemon.json）
$daemonConfig = @{
    "data-root" = $dockerDataDir
    "storage-driver" = "overlay2"
} | ConvertTo-Json

$daemonDir = "$env:APPDATA\Docker"
if (-not (Test-Path $daemonDir)) { New-Item -ItemType Directory -Path $daemonDir -Force | Out-Null }
$daemonPath = "$daemonDir\daemon.json"
$daemonConfig | Out-File -FilePath $daemonPath -Encoding UTF8
Write-Host "daemon.json 寫入: $daemonPath"

Write-Host "`n=== 完成 ===" -ForegroundColor Green
Write-Host "請重新開機，然後啟動 Docker Desktop。"
Write-Host "確認 GPU 支援："
Write-Host "  docker run --rm --gpus all nvidia/cuda:12.6.0-base-ubuntu22.04 nvidia-smi" -ForegroundColor Yellow
