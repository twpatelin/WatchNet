@echo off
title WatchNet Team Setup Assistant
echo ========================================================
echo WatchNet: Automated Setup for Teammates
echo ========================================================
echo.
echo Step 1/2: Setting up Python Virtual Environment & Dependencies...
cd /d "%~dp0backend"
if not exist "venv" (
    echo Creating Python virtual environment in backend\venv...
    python -m venv venv
)
echo Installing backend requirements...
"%~dp0backend\venv\Scripts\python.exe" -m pip install --upgrade pip
"%~dp0backend\venv\Scripts\pip.exe" install -r requirements.txt

echo.
echo Step 2/2: Installing Frontend Node Modules...
cd /d "%~dp0frontend"
call npm install

echo.
echo ========================================================
echo Setup Complete!
echo You can now run WatchNet anytime by double-clicking:
echo   start_watchnet.bat
echo ========================================================
pause
