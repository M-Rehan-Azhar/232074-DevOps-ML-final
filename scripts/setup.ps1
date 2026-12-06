# One-time local setup on Windows. Double-click setup.cmd in the project root, or run:
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
# Output is also written to logs\setup.log.
# Native tools write warnings to stderr; failures are checked via $LASTEXITCODE instead.
$ErrorActionPreference = "Continue"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
New-Item -ItemType Directory -Force logs | Out-Null
Start-Transcript -Path logs\setup.log -Force | Out-Null

function Have($cmd) { [bool](Get-Command $cmd -ErrorAction SilentlyContinue) }

Write-Host "== Toolchain" -ForegroundColor Cyan
foreach ($c in "git", "py", "python", "node", "npm", "docker") {
    if (Have $c) { Write-Host ("{0,-7} {1}" -f $c, ((& $c --version 2>&1) | Select-Object -First 1)) }
    else { Write-Host ("{0,-7} NOT FOUND" -f $c) -ForegroundColor Yellow }
}

# Pick a supported Python (3.12 preferred, 3.13 / 3.11 accepted).
$pyCmd = $null
if (Have "py") {
    foreach ($v in "3.12", "3.13", "3.11") {
        & py "-$v" -c "print()" 2>$null
        if ($LASTEXITCODE -eq 0) { $pyCmd = @("py", "-$v"); break }
    }
}
if (-not $pyCmd -and (Have "python")) {
    $ver = & python -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"
    if ($ver -in "3.11", "3.12", "3.13") { $pyCmd = @("python") }
}
if (-not $pyCmd) { throw "Python 3.11-3.13 not found. Install Python 3.12 from python.org and re-run." }
Write-Host "Using Python: $($pyCmd -join ' ')" -ForegroundColor Green

Write-Host "== Python virtual environment (.venv)" -ForegroundColor Cyan
if (-not (Test-Path .venv\Scripts\python.exe)) {
    if ($pyCmd.Count -gt 1) { & $pyCmd[0] $pyCmd[1] -m venv .venv } else { & $pyCmd[0] -m venv .venv }
}
$py = Join-Path $root ".venv\Scripts\python.exe"
& $py -m pip install --upgrade pip --quiet
& $py -m pip install -r ml\requirements.txt
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }

Write-Host "== Backend tests" -ForegroundColor Cyan
& $py -m pytest -q backend\tests
if ($LASTEXITCODE -ne 0) { throw "backend tests failed" }
& $py -m ruff check backend ml

Write-Host "== Angular dependencies" -ForegroundColor Cyan
if (-not (Have "node")) { throw "Node.js not found. Install Node.js 24 LTS from nodejs.org and re-run." }
$nodeMajor = [int]((& node --version).TrimStart('v').Split('.')[0])
if ($nodeMajor -ne 22 -and $nodeMajor -ne 24) {
    Write-Host "Angular CLI 22 needs Node ^22.22.3 or ^24.15.0 (found $(node --version))." -ForegroundColor Yellow
}
Push-Location frontend
npm ci --no-audit --no-fund
if ($LASTEXITCODE -ne 0) { Pop-Location; throw "npm ci failed" }
npx ng build
if ($LASTEXITCODE -ne 0) { Pop-Location; throw "ng build failed" }
Pop-Location

Write-Host ""
Write-Host "SETUP COMPLETE" -ForegroundColor Green
Write-Host "Run locally:  double-click run-dev.cmd   (Flask :5000 + Angular :4200)"
Write-Host "Run Docker:   double-click docker-up.cmd (needs Docker Desktop running)"
Stop-Transcript | Out-Null
