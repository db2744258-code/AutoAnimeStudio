@echo off
title AutoAnimeStudio - One-Click Windows Setup
cd /d "%~dp0"

echo ========================================================
echo   AutoAnimeStudio - Automatic Windows Setup & Installer
echo ========================================================
echo.

REM 1. Check Python
where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not on PATH.
    echo Installing Python 3.12 via winget...
    winget install --id Python.Python.3.12 -e --accept-source-agreements --accept-package-agreements
    echo.
    echo [IMPORTANT] Please CLOSE this window, open a new one, and run setup_windows.bat again.
    pause
    exit /b 1
)
for /f "tokens=*" %%v in ('python --version') do echo [OK] %%v

REM 2. Check & install FFmpeg
where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo [INFO] FFmpeg not found. Installing via winget...
    winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
    echo [INFO] If FFmpeg still shows missing below, restart your PC/terminal once after setup.
) else (
    echo [OK] FFmpeg is already installed.
)

REM 3. Create virtual environment
if not exist ".venv" (
    echo [INFO] Creating Python virtual environment (.venv)...
    python -m venv .venv
)

REM 4. Upgrade pip and install dependencies
echo [INFO] Installing Python dependencies from requirements.txt...
call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Some packages failed to install. Check your internet connection and retry.
    pause
    exit /b 1
)

echo.
echo ========================================================
echo   Running Environment Check...
echo ========================================================
python main.py --check-env

echo.
echo Setup complete! Next steps:
echo   1. Make sure GEMINI_API_KEY is valid in .env
echo   2. Place client_secrets.json in this folder for YouTube auto-upload
echo   3. Put your anime host PNGs in avatar\ (idle.png, talking.png, etc.)
echo   4. Double-click run_test_no_upload.bat (test) or start_auto_scheduler.bat (24/7 auto)
echo.
pause
