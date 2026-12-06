# Re-runs the full research pipeline. Needs data\multi_platform_social_sentiment_evolution.csv.
#   powershell -ExecutionPolicy Bypass -File scripts\reproduce.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = ".\.venv\Scripts\python.exe"
& $py ml\experiments.py     # E1-E6  -> research\results\experiments.json   (~5 min)
& $py ml\train.py           # production models -> backend\models\          (~3 min)
& $py ml\planner_audit.py   # E7 -> research\results\planner_audit.json      (~1 min)
& $py ml\train.py           # re-run so the model card embeds the planner audit
& $py ml\figures.py         # research\figures\*.png
& $py ml\export_demo.py     # frontend\public\demo\*.json for GitHub Pages
& $py -m pytest -q backend\tests
