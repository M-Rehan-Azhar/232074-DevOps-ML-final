# One-time local setup on Windows (PowerShell, run from the project root):
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

Write-Host "== Python virtual environment (.venv)" -ForegroundColor Cyan
if (-not (Test-Path .venv)) { py -3.12 -m venv .venv }
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r ml\requirements.txt

Write-Host "== Angular dependencies (npm ci)" -ForegroundColor Cyan
Push-Location frontend
npm ci --no-audit --no-fund
Pop-Location

Write-Host "== Backend tests" -ForegroundColor Cyan
.\.venv\Scripts\python.exe -m pytest -q backend\tests

Write-Host "Setup complete. Start the app with: scripts\run-dev.ps1  (or: docker compose up --build)" -ForegroundColor Green
