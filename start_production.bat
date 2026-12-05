@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
title WinGo Production Supervisor (IST +05:30 / RTX CUDA)

echo ========================================================================
echo   WinGo Live AI ^& GPU Production Supervisor (IST +05:30 / RTX 3050)
echo ========================================================================

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Python virtual environment not found at .venv\Scripts\python.exe
    pause
    exit /b 1
)

if not exist "logs" mkdir logs

echo [1/4] Ensuring ports 8000 ^& 8501 are clean and clearing stop sentinels...
".venv\Scripts\python.exe" -m operations.process_control --clear-stop >nul 2>&1

echo [2/4] Running pre-flight system diagnostic...
".venv\Scripts\python.exe" scripts\health_check.py --preflight --quiet
if errorlevel 2 (
    echo [WARNING] Critical issues detected in pre-flight check. Inspecting...
    ".venv\Scripts\python.exe" scripts\health_check.py --preflight
)

echo [3/4] Launching Production Supervisor (Poller + FastAPI + Streamlit UI)...
if "%~1"=="--background" (
    start "WinGo Production Supervisor" /min cmd /c ""%~dp0.venv\Scripts\python.exe" -m operations.supervisor >> logs\supervisor.log 2>&1"
    echo Supervisor launched in background daemon mode.
    timeout /t 5 /nobreak >nul
    echo [4/4] Opening Apple-Style Command Center in browser...
    start "" "http://127.0.0.1:8501"
    endlocal
    exit /b 0
)

start "" "http://127.0.0.1:8501"
echo [4/4] Production Supervisor running in foreground.
echo       Press Ctrl+C to stop all services cleanly.
echo.
".venv\Scripts\python.exe" -m operations.supervisor
endlocal
