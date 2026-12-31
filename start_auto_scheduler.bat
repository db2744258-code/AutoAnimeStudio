@echo off
title AutoAnimeStudio - 24/7 Auto News Scheduler
cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
    echo [ERROR] .venv not found. Run setup_windows.bat first!
    pause
    exit /b 1
)

call ".venv\Scripts\activate.bat"
echo Starting AutoAnimeStudio 24/7 autonomous scheduler (Ctrl+C to stop)...
python scheduler.py
echo.
pause
