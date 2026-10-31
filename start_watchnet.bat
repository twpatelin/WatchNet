@echo off
title WatchNet Master Launcher
echo ========================================================
echo WatchNet: Intelligent Video Surveillance System
echo Starting WatchNet Backend and Frontend servers...
echo ========================================================

start "WatchNet Backend" cmd /k "%~dp0run_backend.bat"
timeout /t 3 /nobreak >nul

start "WatchNet Frontend" cmd /k "%~dp0run_frontend.bat"
timeout /t 4 /nobreak >nul

echo Launching WatchNet in your default web browser...
start http://localhost:5173

echo ========================================================
echo WatchNet is now running!
echo Keep the two opened terminal windows running in the background.
echo To stop WatchNet, simply close those terminal windows.
echo ========================================================
