# WinGo Analytics — Operations & Production Runbook

**Target Environments:** Windows 11 / Windows Server / Linux / Docker Compose  
**Optional Accelerator:** NVIDIA CUDA GPU (tested on RTX 3050 Laptop GPU 4 GB VRAM with automatic CPU fallback)  
**Time Standard:** Storage in `UTC`; presentation in `IST` (`Asia/Kolkata`, `UTC+05:30`)  
**Storage Engine:** DuckDB (`data/database/wingo.duckdb`, configurable via `WINGO_DB_PATH`)  
**Local Endpoints:**
- **Streamlit Dashboard:** `http://127.0.0.1:8501`
- **FastAPI Control & Telemetry Server:** `http://127.0.0.1:8000`
- **Health Checks & Metrics:** `http://127.0.0.1:8000/health`, `/health/live`, `/health/ready`, `/metrics`

---

## 1. Quick Start & Process Supervision

### Windows Launchers
```bat
start_production.bat      :: Checks .venv, clears stale locks, runs health_check.py, starts supervisor
WinGo_Command_Center.bat  :: Interactive operator menu (supervisor, UI-only, stop, diagnostics, status)
stop_platform.bat         :: Sends clean shutdown signal and frees ports 8000 / 8501
```

### Cross-Platform CLI Supervision (`operations/supervisor.py`)
```bash
python operations/supervisor.py --start
python operations/supervisor.py --status
python operations/supervisor.py --stop
```
The supervisor polls child processes (`poller`, `api`, `ui`), tracks restart timestamps in a 10-minute window (`max_restarts=5` before `CIRCUIT_OPEN`), schedules exponential restarts non-blockingly via `next_restart_mono`, updates `logs/heartbeat.json`, and schedules 24-hour SHA-256 DR backups (`keep_count=7`).

---

## 2. GPU VRAM & CPU Fallback Behavior

- `_select_device()` probes free VRAM via `torch.cuda.mem_get_info()`. If free headroom falls below **160 MB**, caches are cleared via `safe_cuda_cleanup()`; if still constrained or on CUDA OOM inside `_TorchBaseClassifier` or `MultiTaskSequenceGPUModel`, execution falls back to CPU cleanly while recording `device_executed`.

---

## 3. Health Diagnostics & Structured Logging

```powershell
.\.venv\Scripts\python.exe scripts/health_check.py
.\.venv\Scripts\python.exe scripts/health_check.py --json
```
Exit codes: `0` healthy, `1` degraded warning, `2` critical failure.

Dual logs are emitted via `core/logging_config.py` (resolved cleanly against `PROJECT_ROOT`):
- `logs/wingo_production.log` (15 MB rotating text, 5 backups)
- `logs/wingo_production.jsonl` (15 MB rotating JSONL for log aggregators)

---

## 4. Security Hardening, TLS & Tunnel Operations

- **Public/Tunnel Mode (`WINGO_PUBLIC_HARDENED=1`):** Disables loopback implicit Admin access, extracts client IPs from verified `CF-Connecting-IP` headers only, enforces RBAC bearer/API-key checks, and validates `X-WinGo-Tunnel-Secret`.
- **Zero-Trust UI Gate (`WINGO_REQUIRE_CF_ACCESS=1`):** Rejects non-loopback `Host` requests to Streamlit unless a valid `Cf-Access-Jwt-Assertion` email is verified.
- **Self-Signed TLS Provisioning:** `python scripts/generate_certs.py --subject localhost --days 365` generates `certs/server.crt` and `certs/server.key` via OpenSSL CLI.
- **Disaster Recovery:** `BackupDRManager` (`operations/backup_dr.py`) flushes DuckDB WALs, verifies SHA-256 checksums in isolated temp sandboxes, and salvages corrupted live DB bytes before overwriting during `restore_backup(..., confirm_restore=True)`.

---

## 5. Docker & Auto-Start Deployment

```bash
docker compose up --build
# Standalone production stack (single supervised container + GPU reservation; do not layer with docker-compose.yml):
docker compose -f docker-compose.prod.yml up -d --build
```
Both Compose files bind host ports to `127.0.0.1` (`8000` / `8501`) and default `WINGO_PUBLIC_HARDENED=1` and `WINGO_REQUIRE_CF_ACCESS=1`; set `WINGO_API_KEY` and `WINGO_TUNNEL_SHARED_SECRET` in `.env` before exposing behind Cloudflare Tunnel. Windows Task Scheduler and Linux systemd templates live in `scripts/windows/` and `scripts/linux/`. Cloudflare Edge Worker deployment notes live in [cloudflare/SECURITY_RUNBOOK.md](cloudflare/SECURITY_RUNBOOK.md).
