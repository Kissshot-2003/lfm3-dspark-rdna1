# Download llama.cpp b13373 Windows Vulkan x64 prebuilt binary into third_party/ (ASCII-only).
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File scripts/fetch_llama.ps1
param(
    [string]$Tag = 'b13373',
    [string]$BaseUrl = 'https://github.com/ggml-org/llama.cpp/releases/download'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$third = Join-Path $root 'third_party'
$binDir = Join-Path $third "llama-bin-$Tag"
if (Test-Path (Join-Path $binDir 'llama-server.exe')) {
    Write-Host "already present: $binDir"
    exit 0
}
New-Item -ItemType Directory -Force -Path $third | Out-Null
$zipName = "llama-$Tag-bin-win-vulkan-x64.zip"
$zipPath = Join-Path $third $zipName
$url = "$BaseUrl/$Tag/$zipName"
Write-Host "downloading $url"
if (-not (Test-Path $zipPath) -or (Get-Item $zipPath).Length -lt 5MB) {
    & curl.exe -L --retry 5 --retry-delay 3 -C - -o $zipPath $url
    if ($LASTEXITCODE -ne 0) { throw "curl failed ($LASTEXITCODE)" }
}
Expand-Archive -Force -Path $zipPath -DestinationPath $binDir
Get-ChildItem $binDir -Filter 'llama-server.exe' | ForEach-Object { Write-Host ("ready: {0}" -f $_.FullName) }
# Note: if direct GitHub download is slow, pass -BaseUrl https://gh-proxy.com/https://github.com/ggml-org/llama.cpp/releases/download
# or reuse an existing release b13373 directory.
