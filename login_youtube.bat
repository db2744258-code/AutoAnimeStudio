@echo off
title AutoAnimeStudio - YouTube Channel Login
cd /d "%~dp0"

if not exist "client_secrets.json" (
    echo [ERROR] client_secrets.json not found in %cd%
    pause
    exit /b 1
)

if not exist ".venv\Scripts\activate.bat" (
    echo [INFO] Virtual environment not found. Running setup_windows.bat first...
    call setup_windows.bat
    if errorlevel 1 exit /b 1
)

call ".venv\Scripts\activate.bat"
echo ========================================================
echo   Opening browser for YouTube OAuth2 Channel Login...
echo   Sign in with your YouTube channel Gmail account!
echo ========================================================
python analytics_fetcher.py
echo.
if exist "token.json" (
    echo [SUCCESS] token.json saved! Future uploads are now 100%% automatic.
) else (
    echo [WARNING] token.json was not created. Check the error above.
)
pause
