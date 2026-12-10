# Build the Vue frontend (Stage C5-R4).
# Usage: .\scripts\build_web.ps1

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$web = Join-Path $root "web"

if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    throw "未找到 npm。请先安装 Node.js（建议 20+）并确保 npm 在 PATH 中。"
}

Push-Location $web
try {
    if (Test-Path "package-lock.json") {
        npm ci
    } else {
        npm install
    }
    if ($LASTEXITCODE -ne 0) { throw "npm 依赖安装失败。" }
    npm run build
    if ($LASTEXITCODE -ne 0) { throw "前端构建失败。" }
    Write-Host "前端构建完成：$web\dist"
} finally {
    Pop-Location
}
