# WinGo Live AI & GPU Analytics — Enterprise Production Runbook

**Edition:** Enterprise Production Grade (`v5.0.0-PROD`)  
**Target Architecture:** Windows 11 Enterprise / Windows Server 2022 / Docker Linux  
**Hardware Profile:** NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM) + Multi-Core x86_64 CPU  
**Time Standard:** Indian Standard Time (`Asia/Kolkata`, `UTC+05:30`)  
**Storage Engine:** DuckDB 1.2+ (`data/database/wingo.duckdb`)  
**Service Endpoints:**
- **Apple-Style Command Center UI:** `http://127.0.0.1:8501`
- **FastAPI AI/GPU REST Server:** `http://127.0.0.1:8000`
- **Prometheus Metrics:** `http://127.0.0.1:8000/metrics`
- **Health Diagnostic Endpoint:** `http://127.0.0.1:8000/health`

---

## 1. Quick Start & Operational Lifecycle

### 1.1 One-Click Production Launch
To launch the complete enterprise platform under full supervisor control with zero manual configuration:
```bat
start_production.bat
```
This launcher automatically:
1. Audits the virtual environment (`.venv\Scripts\python.exe`).
2. Cleans orphaned port locks on **8000** and **8501**.
3. Executes pre-flight diagnostics via `scripts/health_check.py`.
4. Spawns the **Production Supervisor** (`operations/supervisor.py`), orchestrating the YaarWin 30s poller, FastAPI API, and Streamlit UI.
5. Launches the default web browser to `http://127.0.0.1:8501`.

### 1.2 Interactive WinGo Command Center
For operator control with menu-driven choices:
```bat
WinGo_Command_Center.bat
```
Provides:
- `[1] Start WinGo Production Supervisor (Full Platform Auto-Healing)`
- `[2] Start Streamlit Dashboard Only (http://127.0.0.1:8501)`
- `[3] Stop All WinGo Services (Clean Shutdown & Port Release)`
- `[4] Run Enterprise System & GPU Health Diagnostic`
- `[5] Check Service & Process Status`
- `[6] Exit`

### 1.3 Clean Platform Shutdown
To gracefully terminate all background processes, release GPU memory, flush DuckDB commits, and unbind network ports:
```bat
stop_platform.bat
```
Alternatively, trigger the **Kill Switch** directly from the UI header on `http://127.0.0.1:8501`.

---

## 2. Platform Architecture & Supervision

```
                     +--------------------------------------------------+
                     |        WinGo Production Supervisor Daemon        |
                     |             (operations/supervisor.py)           |
                     +--------------------------------------------------+
                             |                  |                 |
            +----------------+                  |                 +-----------------+
            |                                   |                                   |
            v                                   v                                   v
+-----------------------+           +-----------------------+           +-----------------------+
|  Streamlit UI (8501)  |           |   FastAPI App (8000)  |           | YaarWin 30s Poller    |
|  - React Native Style |           |  - /health & /metrics |           |  - Persistent Queue   |
|  - 24-Model GPU Lab   |           |  - Live GPU Inference |           |  - Auto-Failover      |
|  - Parameters & DR    |           |  - REST Scorecard     |           |  - Time-Sync (IST)    |
+-----------------------+           +-----------------------+           +-----------------------+
            |                                   |                                   |
            +-----------------+                 |                 +-----------------+
                              |                 |                 |
                              v                 v                 v
                     +--------------------------------------------------+
                     |           Shared Persistence & Compute           |
                     |  - DuckDB: data/database/wingo.duckdb            |
                     |  - CUDA: NVIDIA RTX 3050 (safe_cuda_cleanup)     |
                     |  - Rotating Logs: logs/wingo_production.log      |
                     |  - Structured SIEM: logs/wingo_production.jsonl  |
                     +--------------------------------------------------+
```

### 2.1 Self-Healing Supervisor Daemon (`operations/supervisor.py`)
The supervisor monitors child processes every 5 seconds. If any process terminates unexpectedly:
1. Evaluates restart counts in a 10-minute sliding window (capped at 5 restarts).
2. Calculates exponential backoff: $t_{\text{backoff}} = \min(30.0, 2^{\text{restarts}})$.
3. Frees any lingering port allocation for the service.
4. Restarts the service and records updated PIDs in `logs/platform_pids.json`.
5. If the circuit threshold (5 restarts / 10 mins) is breached, shifts component to `CIRCUIT_OPEN` and alerts without cascading failures.

---

## 3. GPU VRAM Management & OOM Protection

### 3.1 4 GB Mobile VRAM Constraint
The NVIDIA GeForce RTX 3050 Laptop GPU features 4,096 MB VRAM. When training complex ensembles (Transformer + ResNet + TCN + XGBoost), memory fragmentation can lead to PyTorch out-of-memory errors.

### 3.2 Mitigation Mechanics
1. **Dynamic Device Routing (`analytics/gpu_models.py`):**
   ```python
   _select_device(prefer_gpu=True, min_vram_mb=160.0)
   ```
   Before any neural or gradient-boosted fit, available CUDA memory is probed via `torch.cuda.mem_get_info()`. If headroom is under **160 MB**, memory caches are purged. If free memory remains below 160 MB, execution dynamically routes to the host CPU with an informational log reason.
2. **Proactive Memory Cleanup (`compute/gpu_manager.py`):**
   ```python
   safe_cuda_cleanup()
   ```
   Invokes Python garbage collection `gc.collect()`, PyTorch `torch.cuda.empty_cache()`, and `torch.cuda.ipc_collect()` with full exception insulation, returning telemetry on freed megabytes and available VRAM.

---

## 4. Diagnostics & Enterprise Health Check

Execute the comprehensive CLI health check:
```powershell
.\.venv\Scripts\python.exe scripts/health_check.py
```

### 4.1 CLI Output Sample
```
========================================================================
  WinGo Live AI & GPU Health Diagnostic  [2026-11-16 20:40:00 IST (UTC+05:30)]
========================================================================
 [  PASS  ] Duckdb             : DuckDB operational with 5,971 verified draw records.
 [  PASS  ] Cuda Gpu           : NVIDIA GeForce RTX 3050 Laptop GPU online (3306 MB free / 4096 MB total).
 [  PASS  ] Streamlit Ui       : Streamlit UI responded with HTTP 200 OK.
 [  PASS  ] Fastapi Server     : FastAPI Server responded with HTTP 200 OK.
 [  PASS  ] Ingestion Stream   : Live 30s stream is active (latest draw 18s ago).
 [  PASS  ] Process Registry   : 3 services active. 0 tracked PID(s) dead/terminated.
 [  PASS  ] Watchdog Heartbeat : Watchdog monitor ready (idle baseline).
------------------------------------------------------------------------
 Overall Platform Status : HEALTHY
========================================================================
```

### 4.2 Machine-Readable JSON Output
```powershell
.\.venv\Scripts\python.exe scripts/health_check.py --json
```

---

## 5. Enterprise Security Hardening & Secret Protection

### 5.1 Zero-Leak Credential Redaction (`core/security.py`)
- Automatic pattern matching against Bearer tokens, API keys, passwords, private keys, and session cookies.
- All logs, dictionary dumps, and error tracebacks pass through `sanitize_log_message()` and `mask_sensitive_data()`.
- High-entropy cryptographically secure tokens are generated via `generate_enterprise_token()` ($256$ bits of entropy).

### 5.2 Enterprise HTTP Security Headers
FastAPI (`api/server.py`) enforces strict security response headers:
- `Strict-Transport-Security: max-age=31536000; includeSubDomains`
- `Content-Security-Policy: default-src 'self'; frame-ancestors 'none';`
- `X-Frame-Options: DENY`
- `X-Content-Type-Options: nosniff`
- `Referrer-Policy: strict-origin-when-cross-origin`
- `Permissions-Policy: camera=(), microphone=(), geolocation=()`
- `X-XSS-Protection: 1; mode=block`

### 5.3 TLS / HTTPS Self-Signed Certificate Provisioning
To generate local 2048-bit RSA TLS certificates:
```powershell
.\.venv\Scripts\python.exe scripts/generate_certs.py --subject localhost --days 365
```
Places `certs/server.crt` and `certs/server.key`.

---

## 6. Enterprise Logging & SIEM Ingestion

Application logs are dual-emitted via `core/logging_config.py`:
- **Human-Readable Rotating Text Log:** `logs/wingo_production.log` (15 MB cap, 5 historical archives).
- **Structured JSONL Log for SIEM / Splunk / Datadog / ELK:** `logs/wingo_production.jsonl` (15 MB cap, 5 historical archives).
- Each JSONL line contains:
  ```json
  {
    "timestamp_utc": "2026-11-16T15:10:00.000000+00:00",
    "timestamp_ist": "2026-11-16 20:40:00 IST",
    "level": "INFO",
    "logger": "wingo_supervisor",
    "thread": "MainThread",
    "process_pid": 12344,
    "message": "All services spawned successfully.",
    "module": "supervisor",
    "line": 150
  }
  ```

---

## 7. Storage Compaction, WAL Checkpointing & Backup Retention

### 7.1 DuckDB WAL Checkpointing
To prevent WAL bloat and accelerate read queries:
```python
from database.connection import checkpoint_db
checkpoint_db()
```
Automatically flushes write transactions from `wingo.duckdb.wal` into `wingo.duckdb`.

### 7.2 Automated Backup Retention Pruner (`operations/backup_dr.py`)
- Snapshots created via `BackupDRManager.create_backup()` automatically prune older archives, retaining the **7 most recent snapshots** by default.
- Every snapshot includes an isolated SHA-256 manifest verifying data integrity before and after restores.

---

## 8. Active Watchdog Heartbeat & Dead Man's Switch

- Monitored components emit heartbeats to `logs/heartbeat.json` every 5 seconds.
- The dead-man switch evaluator (`WatchdogManager.check_dead_man_switch(threshold_seconds=60.0)`) flags thread hangs and socket freezes before they impact live forecasting.

---

## 9. Containerized Deployment (`Dockerfile` & `docker-compose.prod.yml`)

### 9.1 Multi-Stage Docker Build
Build the hardened, unprivileged container image:
```bash
docker build -t wingo-analytics:5.0.0 -f Dockerfile .
```

### 9.2 Production Docker Compose
Launch under production bounds with NVIDIA GPU reservations:
```bash
docker compose -f docker-compose.prod.yml up -d
```
Includes:
- Resource limits: 4 CPUs, 6 GB RAM, GPU reservations.
- Isolated persistent volumes: `wingo_data`, `wingo_logs`, `wingo_backups`.
- Built-in 20-second health check.

---

## 10. Windows Service & Auto-Start Configuration

### Option A: Windows Task Scheduler / Service Script (Recommended)
Register the supervisor with highest privileges to run automatically on system boot:
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\windows\install_service.ps1 -Apply
```

### Option B: NSSM (Non-Sucking Service Manager)
```cmd
nssm install WinGoSupervisor "<REPO_ROOT>\start_production.bat"
nssm set WinGoSupervisor AppDirectory "<REPO_ROOT>"
nssm set WinGoSupervisor Start SERVICE_AUTO_START
nssm start WinGoSupervisor
```
