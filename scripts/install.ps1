# IRIS AI - one-time installation (Windows PowerShell 5.1+ / PowerShell 7).
#   powershell -ExecutionPolicy Bypass -File scripts\install.ps1
# Creates backend\.venv (Python 3.12), installs pinned Python packages, installs and builds the frontend,
# downloads + verifies all local models, and creates .env from .env.example if it does not exist.
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

function Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }

Step "Checking Python 3.12"
$pyExe = $null; $pyArgs = @()
try { & py -3.12 -c "import sys" 2>$null; if ($LASTEXITCODE -eq 0) { $pyExe = "py"; $pyArgs = @("-3.12") } } catch {}
if (-not $pyExe) {
    try { $v = & python -c "import sys; print('%d.%d' % sys.version_info[:2])"; if ($v -eq "3.12") { $pyExe = "python" } } catch {}
}
if (-not $pyExe) { throw "Python 3.12 is required (cactus-compute / onnxruntime wheels). Install it from python.org or 'winget install Python.Python.3.12'." }

Step "Checking Node.js"
try { $node = (& node --version) } catch { throw "Node.js 20+ is required. Install it from nodejs.org or 'winget install OpenJS.NodeJS.LTS'." }
Write-Host "node $node"

Step "Creating backend virtual environment"
if (-not (Test-Path "backend\.venv\Scripts\python.exe")) {
    & $pyExe @pyArgs -m venv backend\.venv
}
$vpy = Join-Path $Root "backend\.venv\Scripts\python.exe"
& $vpy -m pip install --upgrade pip --quiet
Step "Installing Python packages (pinned)"
& $vpy -m pip install -r backend\requirements.txt --quiet
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }

Step "Installing and building the frontend"
Push-Location frontend
npm install --no-fund --no-audit
if ($LASTEXITCODE -ne 0) { throw "npm install failed" }
npm run build
if ($LASTEXITCODE -ne 0) { throw "frontend build failed" }
Pop-Location

Step "Configuration"
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env - add your GEMINI_API_KEY to it." -ForegroundColor Yellow
} else { Write-Host ".env already exists (left unchanged)" }

Step "Downloading and verifying models (Shruti, Paradee v1.2, Silero VAD, Cactus engine)"
$env:CACTUS_TELEMETRY = "0"
$env:PYTHONIOENCODING = "utf-8"
& $vpy scripts\download_models.py
if ($LASTEXITCODE -ne 0) { throw "model download/verification failed" }

Write-Host "`nIRIS AI is installed. Start it with:  powershell -ExecutionPolicy Bypass -File scripts\start.ps1" -ForegroundColor Green
