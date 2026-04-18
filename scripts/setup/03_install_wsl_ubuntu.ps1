# 03_install_wsl_ubuntu.ps1
# 安裝 WSL Ubuntu-22.04，VHD 存放在 E:\wsl\Ubuntu-22.04
# 執行方式（以系統管理員身分開啟 PowerShell）：
#   .\scripts\setup\03_install_wsl_ubuntu.ps1
#
# 步驟說明：
#   1. 啟用 WSL 功能
#   2. 安裝 Ubuntu-22.04（預設安裝到 C 槽）
#   3. 匯出後重新匯入到 E:\wsl\Ubuntu-22.04（移動 VHD）

$wslDir = "E:\wsl"
$distroDir = "$wslDir\Ubuntu-22.04"
$tarPath = "$env:TEMP\ubuntu2204.tar"

Write-Host "=== Step 1：啟用 WSL 功能 ===" -ForegroundColor Cyan
wsl --install --no-distribution
Write-Host "WSL 功能已啟用（若提示重新開機請先重開機再繼續）"

Write-Host "`n=== Step 2：安裝 Ubuntu-22.04（暫存至預設位置）===" -ForegroundColor Cyan
wsl --install -d Ubuntu-22.04
Write-Host "Ubuntu-22.04 安裝完成（請先完成初始設定：輸入使用者名稱和密碼）"
Write-Host "完成後按 Ctrl+D 離開 WSL，再繼續執行下方步驟" -ForegroundColor Yellow

Read-Host "`n完成 Ubuntu 初始設定後，按 Enter 繼續移動 VHD"

Write-Host "`n=== Step 3：將 VHD 移動到 E:\wsl\Ubuntu-22.04 ===" -ForegroundColor Cyan
# 匯出為 tar
Write-Host "匯出 Ubuntu-22.04 → $tarPath （可能需要幾分鐘）..."
wsl --export Ubuntu-22.04 $tarPath

# 刪除原始 distro
Write-Host "移除原始安裝..."
wsl --unregister Ubuntu-22.04

# 重新匯入到 E 槽
Write-Host "匯入到 $distroDir ..."
New-Item -ItemType Directory -Path $distroDir -Force | Out-Null
wsl --import Ubuntu-22.04 $distroDir $tarPath --version 2

# 設為預設
wsl --set-default Ubuntu-22.04

Write-Host "`n=== 確認 ===" -ForegroundColor Green
wsl -l -v
Write-Host "`n✅ Ubuntu-22.04 已安裝至 $distroDir"
Write-Host "VHD 檔案位置: $distroDir\ext4.vhdx"

# 清理暫存
Remove-Item $tarPath -ErrorAction SilentlyContinue
Write-Host "暫存 tar 已清除"

Write-Host "`n下一步："
Write-Host "  wsl -d Ubuntu-22.04" -ForegroundColor Yellow
Write-Host "  bash scripts/setup/04_setup_wsl_env.sh" -ForegroundColor Yellow
