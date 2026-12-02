# IRIS AI - start with one command:
#   powershell -ExecutionPolicy Bypass -File scripts\start.ps1
# Options:  -Dev        run the Vite dev server (hot reload) on :5180 alongside the backend (same as: npm run dev)
#           -NoBrowser  do not open the browser
param([switch]$Dev, [switch]$NoBrowser)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$vpy = Join-Path $Root "backend\.venv\Scripts\python.exe"
if (-not (Test-Path $vpy)) { throw "Not installed yet. Run: powershell -ExecutionPolicy Bypass -File scripts\install.ps1" }
if (-not (Test-Path ".env")) { Copy-Item ".env.example" ".env" }
$key = (Get-Content ".env" | Where-Object { $_ -match "^\s*GEMINI_API_KEY\s*=\s*\S+" })
if (-not $key -and -not $env:GEMINI_API_KEY) {
    Write-Host "GEMINI_API_KEY is empty in .env - Iris will load her local models but cannot answer until you add it." -ForegroundColor Yellow
}

$port = 8765
$portLine = Get-Content ".env" | Where-Object { $_ -match "^\s*PORT\s*=\s*(\d+)" }
if ($portLine) { $port = [int]($portLine -replace "^\s*PORT\s*=\s*", "") }

# rebuild the UI when its sources are newer than the build
$dist = "frontend\dist\index.html"
$newest = Get-ChildItem frontend\src, frontend\public, frontend\index.html -Recurse -File | Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $Dev -and (-not (Test-Path $dist) -or $newest.LastWriteTime -gt (Get-Item $dist).LastWriteTime)) {
    Write-Host "Building the interface..." -ForegroundColor Cyan
    Push-Location frontend; npm run build | Out-Host; Pop-Location
}

$env:CACTUS_TELEMETRY = "0"
$env:PYTHONIOENCODING = "utf-8"
$url = if ($Dev) { "http://127.0.0.1:5180" } else { "http://127.0.0.1:$port" }
if ($Dev) { $env:ALLOWED_ORIGINS = "http://127.0.0.1:5180,http://localhost:5180,http://127.0.0.1:$port,http://localhost:$port"; $env:IRIS_BACKEND_PORT = "$port" }
$vite = $null
if ($Dev) {
    $vite = Start-Process -FilePath "npm.cmd" -ArgumentList "run", "dev:ui" -WorkingDirectory (Join-Path $Root "frontend") -PassThru -WindowStyle Minimized
}
if (-not $NoBrowser) {
    Start-Job -ScriptBlock {
        param($p, $u)
        for ($i = 0; $i -lt 120; $i++) {
            try { Invoke-WebRequest -UseBasicParsing "http://127.0.0.1:$p/api/health" -TimeoutSec 1 | Out-Null; Start-Process $u; break } catch { Start-Sleep -Milliseconds 500 }
        }
    } -ArgumentList $port, $url | Out-Null
}
Write-Host "IRIS AI -> $url   (Ctrl+C to stop)" -ForegroundColor Green
try {
    & $vpy -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port $port --log-level info
} finally {
    if ($vite) { Stop-Process -Id $vite.Id -Force -ErrorAction SilentlyContinue }
}
