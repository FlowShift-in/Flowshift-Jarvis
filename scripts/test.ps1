# Run the automated test suite (unit, real-model integration, WebSocket, live Gemini when a key is set).
#   powershell -ExecutionPolicy Bypass -File scripts\test.ps1
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"
$env:CACTUS_TELEMETRY = "0"
Push-Location (Join-Path $Root "backend")
& .\.venv\Scripts\python.exe -m pytest -q @args
$code = $LASTEXITCODE
Pop-Location
Push-Location (Join-Path $Root "frontend")
npx tsc -b
Pop-Location
exit $code
