@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ========================================================================
echo   WinGo Live AI ^& GPU Command Center  (IST +05:30 / RTX CUDA Ready)
echo ========================================================================

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Python virtual environment not found at .venv\Scripts\python.exe
    pause
    exit /b 1
)

if not exist "logs" mkdir logs

echo [1/4] Stopping any previous WinGo background services and freeing ports...
".venv\Scripts\python.exe" -m operations.process_control --kill-all >nul 2>&1
".venv\Scripts\python.exe" -m operations.process_control --clear-stop >nul 2>&1

if "%~1"=="--ui-only" (
    echo Starting Streamlit Dashboard only on http://127.0.0.1:8501 ...
    start "WinGo Command Center UI" /min cmd /c ""%~dp0.venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501 --server.headless true >> logs\ui_stdout.log 2>&1"
    timeout /t 3 /nobreak >nul
    start "" "http://127.0.0.1:8501"
    echo Streamlit launched in standalone mode.
    endlocal
    exit /b 0
)

echo [2/4] Starting WinGo Live YaarWin 30s Poller + Backfill...
start "WinGo Live Poller" /min cmd /c ""%~dp0.venv\Scripts\python.exe" run_poller.py --mode yaarwin --type-id 30 --interval 30 --backfill-pages 3 >> logs\poller_stdout.log 2>&1"

echo [3/4] Starting FastAPI AI/GPU Control Server on http://127.0.0.1:8000 ...
start "WinGo FastAPI Server" /min cmd /c ""%~dp0.venv\Scripts\python.exe" -m uvicorn api.server:app --host 127.0.0.1 --port 8000 >> logs\api_stdout.log 2>&1"

echo [4/4] Starting Apple-Style Enterprise Dashboard on http://127.0.0.1:8501 ...
start "WinGo Command Center UI" /min cmd /c ""%~dp0.venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501 --server.headless true >> logs\ui_stdout.log 2>&1"

echo.
echo Waiting for Live Dashboard ^& API health checks and activating Continuous AI/GPU Training...
".venv\Scripts\python.exe" -m operations.process_control --wait-and-activate

echo Opening http://127.0.0.1:8501 in your browser...
start "" "http://127.0.0.1:8501"
echo.
echo All services launched. Run stop_platform.bat or use the UI Kill Switch to exit.
endlocal
