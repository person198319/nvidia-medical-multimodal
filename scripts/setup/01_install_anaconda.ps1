# 01_install_anaconda.ps1
# 下載並安裝 Anaconda3 到 E:\anaconda3
# 執行方式（以系統管理員身分開啟 PowerShell）：
#   Set-ExecutionPolicy RemoteSigned -Scope CurrentUser
#   .\scripts\setup\01_install_anaconda.ps1

$installerUrl = "https://repo.anaconda.com/archive/Anaconda3-2024.10-1-Windows-x86_64.exe"
$installerPath = "$env:TEMP\Anaconda3-installer.exe"
$installDir = "E:\anaconda3"

Write-Host "=== 下載 Anaconda3 ===" -ForegroundColor Cyan
if (-not (Test-Path $installerPath)) {
    Invoke-WebRequest -Uri $installerUrl -OutFile $installerPath -UseBasicParsing
    Write-Host "下載完成: $installerPath"
} else {
    Write-Host "已存在，跳過下載: $installerPath"
}

Write-Host "`n=== 安裝 Anaconda3 → $installDir ===" -ForegroundColor Cyan
# /S = 靜默安裝, /D = 安裝目錄（必須是最後一個參數，不能有引號）
Start-Process -FilePath $installerPath -ArgumentList "/S /RegisterPython=0 /AddToPath=0 /D=$installDir" -Wait -NoNewWindow

Write-Host "`n=== 確認安裝 ===" -ForegroundColor Cyan
if (Test-Path "$installDir\Scripts\conda.exe") {
    Write-Host "✅ Anaconda 安裝成功: $installDir" -ForegroundColor Green
    & "$installDir\Scripts\conda.exe" --version
} else {
    Write-Host "❌ 安裝失敗，請手動確認" -ForegroundColor Red
}

Write-Host "`n=== 初始化 conda（加入 PATH）===" -ForegroundColor Cyan
Write-Host "請執行以下指令完成初始化（在一般 PowerShell 視窗）："
Write-Host "  E:\anaconda3\Scripts\conda.exe init powershell" -ForegroundColor Yellow
Write-Host "  E:\anaconda3\Scripts\conda.exe init bash" -ForegroundColor Yellow
Write-Host "然後重新開啟終端機。"
