# Download WP1 GGUF models (targets + DSpark drafters) via hf-mirror (ASCII-only for Windows PowerShell 5.1).
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File scripts/download_models.ps1 [-Targets Q4_K_M,Q8_0,F16] [-Drafters Q8_0,F16]
param(
    [string[]]$Targets = @('Q4_K_M', 'Q8_0', 'F16'),
    [string[]]$Drafters = @('Q8_0', 'F16')
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$modelDir = Join-Path $root 'models'
New-Item -ItemType Directory -Force -Path $modelDir | Out-Null
$base = if ($env:HF_ENDPOINT) { $env:HF_ENDPOINT.TrimEnd('/') } else { 'https://hf-mirror.com' }

foreach ($q in $Targets) {
    $file = "LFM3-1.7B-$q.gguf"
    $out = Join-Path $modelDir $file
    if ((Test-Path $out) -and (Get-Item $out).Length -gt 500MB) {
        Write-Host "already present: $file"
        continue
    }
    $url = "$base/LiquidAI/LFM3-1.7B-GGUF/resolve/main/$file"
    Write-Host "downloading $url"
    & curl.exe -L --retry 5 --retry-delay 3 -C - -o $out $url
    if ($LASTEXITCODE -ne 0) { throw "curl failed ($LASTEXITCODE) for $file" }
    Get-Item $out | ForEach-Object { Write-Host ("{0}: {1:N1} MiB" -f $_.Name, ($_.Length / 1MB)) }
}

foreach ($q in $Drafters) {
    $file = "LFM3-1.7B-DSpark-$q.gguf"
    $out = Join-Path $modelDir $file
    if ((Test-Path $out) -and (Get-Item $out).Length -gt 100MB) {
        Write-Host "already present: $file"
        continue
    }
    $url = "$base/rasyosef/LFM3-1.7B-DSpark-GGUF/resolve/main/$file"
    Write-Host "downloading $url"
    & curl.exe -L --retry 5 --retry-delay 3 -C - -o $out $url
    if ($LASTEXITCODE -ne 0) { throw "curl failed ($LASTEXITCODE) for $file" }
    Get-Item $out | ForEach-Object { Write-Host ("{0}: {1:N1} MiB" -f $_.Name, ($_.Length / 1MB)) }
}
