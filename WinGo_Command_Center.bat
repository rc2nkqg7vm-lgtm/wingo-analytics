@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
title WinGo AI ^& GPU Command Center

echo ========================================================================
echo   WinGo Live AI ^& GPU Command Center  (IST +05:30 / RTX 3050 CUDA)
echo ========================================================================
echo.
echo   [1] Start WinGo Production Supervisor (Full Auto-Healing Platform)
echo   [2] Start Streamlit Dashboard Only (http://127.0.0.1:8501)
echo   [3] Stop All WinGo Services (Clean Shutdown ^& Port Release)
echo   [4] Run Enterprise System ^& GPU Health Diagnostic
echo   [5] Check Service ^& Process Status
echo   [6] Exit
echo.
choice /C 123456 /D 1 /T 5 /M "Select option [1-6] (Auto-starting [1] in 5s)"
if errorlevel 6 exit /b 0
if errorlevel 5 goto check_status
if errorlevel 4 goto run_diagnostic
if errorlevel 3 goto stop_all
if errorlevel 2 goto start_ui
if errorlevel 1 goto start_production

:start_production
call "%~dp0start_production.bat"
goto end

:start_ui
call "%~dp0start_platform.bat" --ui-only
goto end

:stop_all
call "%~dp0stop_platform.bat"
goto end

:run_diagnostic
".venv\Scripts\python.exe" scripts\health_check.py
pause
goto end

:check_status
".venv\Scripts\python.exe" -m operations.supervisor --status
pause
goto end

:end
endlocal
