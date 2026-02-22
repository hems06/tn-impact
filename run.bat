@echo off
echo ============================================================
echo   DefectLens - AI Visual Defect Detection System
echo ============================================================
echo.

:: Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH.
    echo Please install Python 3.9+ from https://www.python.org/
    pause
    exit /b 1
)

:: Install dependencies
echo [1/2] Installing dependencies...
cd /d "%~dp0backend"
pip install -r requirements.txt --quiet
if errorlevel 1 (
    echo [ERROR] Failed to install dependencies.
    pause
    exit /b 1
)

echo.
echo [2/2] Starting server...
echo.
echo ============================================================
echo   Open in browser: http://localhost:8000
echo   On phone (same WiFi): http://YOUR_PC_IP:8000
echo   API docs: http://localhost:8000/docs
echo   Press Ctrl+C to stop
echo ============================================================
echo.

python main.py
pause
