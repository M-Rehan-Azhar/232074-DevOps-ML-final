# Builds and starts the full stack with Docker Compose, waits for health checks,
# smoke-tests it and opens the browser. Output also goes to logs\docker.log.
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
New-Item -ItemType Directory -Force logs | Out-Null
Start-Transcript -Path logs\docker.log -Force | Out-Null
docker version --format "Docker engine {{.Server.Version}}"
if ($LASTEXITCODE -ne 0) { Write-Host "Docker engine not reachable - start Docker Desktop first." -ForegroundColor Red; Stop-Transcript | Out-Null; exit 1 }
docker compose build
docker compose up -d --wait --wait-timeout 180
docker compose ps
Write-Host "== Smoke test" -ForegroundColor Cyan
Invoke-RestMethod http://localhost:5000/health | ConvertTo-Json -Compress
Invoke-RestMethod http://localhost:4200/api/health | ConvertTo-Json -Compress
$body = Get-Content backend\test_payload.json -Raw
$r = Invoke-RestMethod -Method Post -Uri http://localhost:4200/api/predict -ContentType "application/json" -Body $body
Write-Host ("RAV probability {0:N3} | reach probability {1:N3}" -f $r.rav.probability, $r.reach.probability) -ForegroundColor Green
Start-Process "http://localhost:4200"
Write-Host "Stop with: docker compose down"
Stop-Transcript | Out-Null
