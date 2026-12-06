# Starts Flask (port 5000) and Angular (port 4200) in two new PowerShell windows.
#   powershell -ExecutionPolicy Bypass -File scripts\run-dev.ps1
$root = Split-Path $PSScriptRoot -Parent
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root'; .\.venv\Scripts\python.exe backend\app.py"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root\frontend'; npx ng serve --proxy-config proxy.conf.json --open"
Write-Host "Flask:   http://127.0.0.1:5000/api/health"
Write-Host "Angular: http://localhost:4200"
