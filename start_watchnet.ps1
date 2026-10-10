# WatchNet PowerShell Launcher
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "WatchNet: Intelligent Video Surveillance System" -ForegroundColor Cyan
Write-Host "Starting Backend and Frontend servers..." -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

# 1. Start Backend in a new window
$backendDir = Join-Path $scriptDir "backend"
$uvicornPath = "C:\Users\HP\.gemini\antigravity\scratch\watchnet\venv\Scripts\uvicorn.exe"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$backendDir'; Write-Host 'Starting WatchNet Backend on http://127.0.0.1:8000...' -ForegroundColor Green; & '$uvicornPath' app.main:app --host 127.0.0.1 --port 8000 --reload"

Start-Sleep -Seconds 3

# 2. Start Frontend in a new window
$frontendDir = Join-Path $scriptDir "frontend"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$frontendDir'; Write-Host 'Starting WatchNet Frontend on http://localhost:5173...' -ForegroundColor Green; npm run dev"

Start-Sleep -Seconds 3

# 3. Open browser
Write-Host "Launching WatchNet in your browser..." -ForegroundColor Yellow
Start-Process "http://localhost:5173"

Write-Host "`nWatchNet is running!" -ForegroundColor Green
Write-Host "Keep the two opened PowerShell windows open." -ForegroundColor Gray
