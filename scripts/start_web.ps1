# Start the ArcFace Web app on 127.0.0.1 (local mode).
# Usage: .\scripts\start_web.ps1 [-Port 8000]
# Prerequisites: pip install -r requirements.txt -r requirements-face.txt -r requirements-web.txt
#                .\scripts\build_web.ps1

param([int]$Port = 8000)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Test-EnvValue($name) {
    $item = Get-Item -Path "Env:$name" -ErrorAction SilentlyContinue
    return ($null -ne $item) -and (-not [string]::IsNullOrWhiteSpace($item.Value))
}

if (-not (Test-Path "web/dist/index.html")) {
    throw "前端尚未构建。请先运行：.\scripts\build_web.ps1"
}

if (-not (Test-EnvValue "ARCFACE_WEB_CONFIG")) {
    $missing = @()
    foreach ($name in @("ARCFACE_CHECKPOINT", "ARCFACE_SCRFD_MODEL", "ARCFACE_DATABASE")) {
        if (-not (Test-EnvValue $name)) { $missing += $name }
    }
    if ($missing.Count -gt 0) {
        throw "请设置环境变量：$($missing -join ', ')；或设置 ARCFACE_WEB_CONFIG 指向 JSON 配置。"
    }
}

$env:ARCFACE_WEB_MODE = "local"
$python = if (Test-EnvValue "CONDA_PREFIX") { Join-Path $env:CONDA_PREFIX "python.exe" } else { "python" }
Write-Host "启动本机模式：http://127.0.0.1:$Port"
Write-Host "按 Ctrl+C 停止服务。"
& $python -m app.api --host 127.0.0.1 --port $Port
