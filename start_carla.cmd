@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start_carla.ps1"
if errorlevel 1 (
    echo CARLA verification failed. Check the message above.
    pause
    exit /b 1
)
