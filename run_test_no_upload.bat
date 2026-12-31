@echo off
title AutoAnimeStudio - Local Test (No Upload)
cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
    echo [ERROR] .venv not found. Run setup_windows.bat first!
    pause
    exit /b 1
)

call ".venv\Scripts\activate.bat"
python main.py --skip-upload
echo.
echo Check generated_videos\ for the final MP4, voiceover.wav, and thumbnail.jpg!
pause
