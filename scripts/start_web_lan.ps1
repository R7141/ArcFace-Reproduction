# Start the ArcFace Web app for trusted LAN access (LAN mode).
# Usage: .\scripts\start_web_lan.ps1 [-Port 8000]
# Prerequisites: pip install -r requirements.txt -r requirements-face.txt -r requirements-web.txt
#                .\scripts\build_web.ps1
#
# Security: use only on a trusted private network. Do not forward this port on
# the router or expose it to the public internet. The access token is printed
# once to this console only and is never written to the application log.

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

$generatedToken = $false
if (-not (Test-EnvValue "ARCFACE_WEB_TOKEN")) {
    $env:ARCFACE_WEB_TOKEN = [guid]::NewGuid().ToString("N")
    $generatedToken = $true
}

$env:ARCFACE_WEB_MODE = "lan"

$address = $null
try {
    $route = Get-NetRoute -DestinationPrefix "0.0.0.0/0" -ErrorAction SilentlyContinue |
        Sort-Object RouteMetric |
        Select-Object -First 1
    if ($route) {
        $address = (Get-NetIPAddress -AddressFamily IPv4 -InterfaceIndex $route.ifIndex -ErrorAction SilentlyContinue |
            Where-Object { $_.IPAddress -notlike "169.254.*" } |
            Select-Object -First 1).IPAddress
    }
} catch {
    $address = $null
}
if (-not $address) {
    try {
        $address = (Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
            Where-Object {
                $_.IPAddress -notlike "127.*" -and
                $_.IPAddress -notlike "169.254.*" -and
                $_.PrefixOrigin -ne "WellKnown"
            } |
            Select-Object -First 1).IPAddress
    } catch {
        $address = $null
    }
}
if (-not $address) { $address = "<本机局域网IP>" }

Write-Host "安全警告：仅用于可信私人网络；不要做公网端口转发，不要暴露到互联网。"
Write-Host "访问地址：http://${address}:$Port"
if ($generatedToken) {
    Write-Host "访问令牌（仅本次控制台显示）：$($env:ARCFACE_WEB_TOKEN)"
    Write-Host "请将令牌填入 Web 页面“设置”页并妥善保管。"
} else {
    Write-Host "访问令牌：使用环境变量 ARCFACE_WEB_TOKEN（不会再次显示）。"
}
Write-Host "如果其他设备无法访问，请检查 Windows 防火墙入站规则（TCP $Port）；不要默认以管理员启动。"
$python = if (Test-EnvValue "CONDA_PREFIX") { Join-Path $env:CONDA_PREFIX "python.exe" } else { "python" }
Write-Host "按 Ctrl+C 停止服务。"
& $python -m app.api --host 0.0.0.0 --port $Port
