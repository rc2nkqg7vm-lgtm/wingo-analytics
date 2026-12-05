# Deployment, Runtime Startup & OS Service Guide

## Startup & Container Artifacts
- **Windows Launchers:** `start_platform.bat`, `run_poller.bat`, `poller.bat`, `run_dashboard.bat`, `run_ml_analysis.bat`, `ml.bat`
- **Linux / POSIX Launchers:** `start_platform.sh`, `run_dashboard.sh`
- **Windows Task Scheduler Installer:** `scripts/windows/install_task_scheduler.ps1`
- **Linux Systemd Units:** `scripts/linux/wingo-poller.service`, `scripts/linux/wingo-api.service`
- **Container Stack:** `Dockerfile`, `docker-compose.yml`
- **CI Workflow:** `.github/workflows/ci.yml`
- **Pinned Lockfile:** `requirements.lock` (`90` packages under `.venv` Python 3.12)

## Local Execution Commands
```powershell
.\.venv\Scripts\python.exe run_poller.py --once
.\.venv\Scripts\python.exe run_ml_analysis.py --tier fast
.\.venv\Scripts\python.exe -m uvicorn api.server:app --host 127.0.0.1 --port 8000
.\.venv\Scripts\python.exe -m streamlit run app.py
```
