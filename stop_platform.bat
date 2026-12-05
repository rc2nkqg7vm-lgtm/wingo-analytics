@echo off
setlocal
cd /d "%~dp0"
echo Stopping all WinGo Analytics services (Supervisor, Poller, GPU/ML Trainer, FastAPI, Streamlit)...
".venv\Scripts\python.exe" -m operations.supervisor --stop >nul 2>&1
".venv\Scripts\python.exe" -m operations.process_control --kill-all
echo Shutdown signal dispatched cleanly and ports released.
timeout /t 2 /nobreak >nul
endlocal
