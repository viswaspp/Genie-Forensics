# Launch GENIE-Forensics Backend API & Frontend Dashboard

$env:GENIE_API_TOKEN = "genie-forensics-secret-token-32-chars-min"
$env:GENIE_CHECKPOINT = "runs/baseline/best.pt"
$env:GENIE_WORK = "work"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  GENIE-Forensics: Neural Steganalysis Platform Launch" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

Write-Host "`n[1/2] Starting FastAPI Backend on http://127.0.0.1:8000..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "`$env:PYTHONPATH='src'; `$env:GENIE_API_TOKEN='$env:GENIE_API_TOKEN'; `$env:GENIE_CHECKPOINT='$env:GENIE_CHECKPOINT'; `$env:GENIE_WORK='$env:GENIE_WORK'; python -m uvicorn genie.api:app --host 127.0.0.1 --port 8000"

Start-Sleep -Seconds 2

Write-Host "[2/2] Starting React Vite Dashboard on http://localhost:5173..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "npm --prefix frontend run dev"

Write-Host "`n----------------------------------------------------------" -ForegroundColor Yellow
Write-Host "  Web Dashboard:  http://localhost:5173" -ForegroundColor Yellow
Write-Host "  API Docs:       http://127.0.0.1:8000/docs" -ForegroundColor Yellow
Write-Host "  Bearer Token:   $env:GENIE_API_TOKEN" -ForegroundColor Yellow
Write-Host "----------------------------------------------------------`n" -ForegroundColor Yellow
