@echo off
title WatchNet - FastAPI Backend Server
cd /d "%~dp0backend"
echo ========================================================
echo WatchNet Backend Server (FastAPI + YOLOv8 + Threat Engine)
echo URL: http://127.0.0.1:8000
echo API Docs: http://127.0.0.1:8000/docs
echo ========================================================

REM 1. Check local backend venv
if exist "%~dp0backend\venv\Scripts\uvicorn.exe" (
    echo Using local backend virtual environment...
    "%~dp0backend\venv\Scripts\uvicorn.exe" app.main:app --host 127.0.0.1 --port 8000 --reload
    goto end
)

REM 2. Check root virtual environment
if exist "%~dp0venv\Scripts\uvicorn.exe" (
    echo Using root virtual environment...
    "%~dp0venv\Scripts\uvicorn.exe" app.main:app --host 127.0.0.1 --port 8000 --reload
    goto end
)

REM 3. Check sibling workspace venv
if exist "%~dp0..\watchnet\venv\Scripts\uvicorn.exe" (
    echo Using workspace virtual environment...
    "%~dp0..\watchnet\venv\Scripts\uvicorn.exe" app.main:app --host 127.0.0.1 --port 8000 --reload
    goto end
)

REM 3. Fallback to system Python / Uvicorn
echo Using system Python / Uvicorn...
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

:end
pause
