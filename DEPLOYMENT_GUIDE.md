# Deployment, Runtime Startup & OS Service Guide

## Startup, Container & CI Artifacts
- **Windows Launchers (`9` scripts):** `WinGo_Command_Center.bat`, `start_production.bat`, `start_platform.bat`, `stop_platform.bat`, `run_poller.bat`, `poller.bat`, `run_dashboard.bat`, `run_ml_analysis.bat`, `ml.bat`
- **Linux / POSIX Launchers (`2` scripts):** `start_platform.sh`, `run_dashboard.sh`
- **Windows Service / Task Scheduler Scripts:** `scripts/windows/install_task_scheduler.ps1`, `scripts/windows/install_service.ps1`
- **Linux Systemd Units:** `scripts/linux/wingo-poller.service`, `scripts/linux/wingo-api.service`
- **Container Stack:** `Dockerfile` (multi-stage non-root image), `docker-compose.yml` (`api`, `poller`, `dashboard` services with `entrypoint: []` overriding the supervisor entrypoint), `docker-compose.prod.yml` (NVIDIA GPU reservation overlay), `.dockerignore`
- **Cloudflare Edge Gateway:** `cloudflare/wingo-web/` (`cloudflare.config.ts`, React SPA, Worker, Vitest tests; see [cloudflare/SECURITY_RUNBOOK.md](cloudflare/SECURITY_RUNBOOK.md))
- **CI Workflow:** `.github/workflows/ci.yml` (`lint-and-test`, `cloudflare-wingo-web`, non-blocking `dependency-audit`, Node 24 compatible `actions/checkout@v7`, `actions/setup-python@v7`, `actions/setup-node@v6`)
- **Dependencies:** `requirements.txt` (runtime + ML/DL dependencies), `requirements-dev.txt` (`pytest`, `hypothesis`, `ruff`), `pyproject.toml`, `requirements.lock`

## Local Execution Commands
```powershell
pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe run_poller.py --once
.\.venv\Scripts\python.exe run_ml_analysis.py --tier fast
.\.venv\Scripts\python.exe -m uvicorn api.server:app --host 127.0.0.1 --port 8000
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Container Launch
```bash
docker compose up --build
# or production overlay:
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build
```
