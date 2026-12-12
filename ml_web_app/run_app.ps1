$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path "artifacts\model_bundle.joblib") -or -not (Test-Path "artifacts\dashboard_data.json")) {
    Write-Host "Chua co model artifacts. Dang chay train_model.py..." -ForegroundColor Cyan
    python train_model.py
}

Write-Host "Dang khoi dong web demo tai http://127.0.0.1:8000 ..." -ForegroundColor Green
python -m uvicorn app:app --host 127.0.0.1 --port 8000
