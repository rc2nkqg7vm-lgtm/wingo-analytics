@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" run_ml_analysis.py %*
) else (
    python run_ml_analysis.py %*
)
endlocal
