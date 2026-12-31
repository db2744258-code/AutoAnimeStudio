@echo off
title AutoAnimeStudio - Run Once and Upload
cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
    echo [ERROR] .venv not found. Run setup_windows.bat first!
    pause
    exit /b 1
)

call ".venv\Scripts\activate.bat"
python main.py
echo.
pause
