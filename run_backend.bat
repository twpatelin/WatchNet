@echo off
title WatchNet - FastAPI Backend Server
cd /d "%~dp0backend"
echo ========================================================
echo WatchNet Backend Server (FastAPI + YOLOv8 + Threat Engine)
echo URL: http://127.0.0.1:8000
echo API Docs: http://127.0.0.1:8000/docs
echo ========================================================
..\..\watchnet\venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --reload
pause
