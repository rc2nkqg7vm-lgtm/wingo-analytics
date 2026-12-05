@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" run_poller.py %*
) else (
    python run_poller.py %*
)
endlocal
