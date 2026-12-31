@echo off
title AutoAnimeStudio - One-Click Windows Setup
cd /d "%~dp0"

echo ========================================================
echo   AutoAnimeStudio - Automatic Windows Setup and Installer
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

REM 2. Check and install FFmpeg
where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo [INFO] FFmpeg not found. Attempting install via winget...
    winget install --id Gyan.FFmpeg -e --source winget --accept-source-agreements --accept-package-agreements
    if errorlevel 1 (
        echo [WARN] winget FFmpeg install failed - likely because PowerShell is Run as Administrator.
        echo [TIP] Run "winget install Gyan.FFmpeg" in a normal non-Admin PowerShell window.
        echo       imageio-ffmpeg inside requirements.txt also provides a fallback FFmpeg binary.
    )
) else (
    echo [OK] FFmpeg is already installed.
)

REM 3. Create virtual environment
if not exist ".venv\Scripts\python.exe" (
    echo [INFO] Creating Python virtual environment in .venv ...
    python -m venv .venv
)

REM 4. Upgrade pip and install dependencies
echo [INFO] Installing Python dependencies from requirements.txt...
call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Some packages failed to install. Check your internet connection or Python version.
    echo [TIP] On Windows, Python 3.12 gives the smoothest wheel compatibility.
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
echo   1. Put GEMINI_API_KEY in .env
echo   2. Put client_secrets.json in this folder for YouTube auto-upload
echo   3. Double-click login_youtube.bat (first time only)
echo   4. Double-click run_test_no_upload.bat or start_auto_scheduler.bat
echo.
pause
