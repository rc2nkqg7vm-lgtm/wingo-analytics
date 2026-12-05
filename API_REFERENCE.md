# FastAPI Monitoring, Control & Research API Reference (`API_REFERENCE.md`)

**Module:** [`api/server.py`](api/server.py) (`create_app`, `app`) | **OpenAPI Schema:** `/docs`, `/openapi.json`

---

## 1. Security, Headers & Rate Limiting

- **Correlation Tracing:** Every request accepts or auto-generates `X-Correlation-ID` and returns it in response headers.
- **Security Headers:** `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Cache-Control: no-store`.
- **Rate Limiting:** `_SlidingRateLimiter` enforces per-client IP sliding 60-second request quotas (HTTP `429 Too Many Requests` + `Retry-After: 60` on overflow; health endpoints exempt).
- **RBAC Auth (`operations/auth.py`):** Accepts `Authorization: Bearer <token>` or `X-API-Key: <token>`. Roles follow hierarchy `Viewer (1) < Operator (2) < Admin (3)`. Enforced strictly whenever `operations.auth_required=True` or any bearer token is supplied.
- **IST Display Standard:** Time and forecast endpoints return `timezone: "IST (UTC+05:30)"` and formatted `*_ist` timestamps alongside ISO UTC audit fields.
- **Zero Wagering / Betting Endpoints:** Zero `/predict`, `/betting`, `/signal`, or `/stake` endpoints are exposed; forecasting lives strictly under research/analysis `/api/v1/forecast/live` with calibrated holdout metrics vs `50%`/`10%` Null baselines.

---

## 2. Endpoints Inventory

| Method | Path | Role | Purpose |
|---|---|---|---|
| `GET` | `/health/live` | Public | Liveness probe with UTC & IST timestamps |
| `GET` | `/health/ready` | Public | DuckDB connectivity, row count, IST timestamp & `WatchdogManager` operational mode (`503` if unready) |
| `GET` | `/metrics` | Public | Prometheus text format metrics (uptime, RSS, CPU, NVML GPU, latency quantiles, counters) |
| `GET` | `/api/v1/feed` | Viewer | Live fetcher status, recent ring buffer draws, host system snapshot |
| `GET` | `/api/v1/sources` | Viewer | Multi-source failover registry health & WebSocket status (live-only by default) |
| `GET` | `/api/v1/time` | Viewer | Synchronized IST (`+05:30`) & UTC clock calibration snapshot (offset ms, RTT uncertainty ms, drift ppm) |
| `GET` | `/api/v1/forecast/live` | Viewer | Next-1 & Next-5 AI/GPU/Markov predictions (Size, Color, Digit `0–9`, calibrated probabilities, Reference Basis) + GPU live statistical report |
| `GET` | `/api/v1/training/live/status` | Viewer | Continuous live trainer & managed process telemetry (`IST`) |
| `POST` | `/api/v1/training/live/start` | Operator | Start continuous simultaneous GPU training loop (`default` / `pro` / `high_performance`) |
| `POST` | `/api/v1/training/live/stop` | Operator | Gracefully stop continuous live AI/GPU trainer |
| `POST` | `/api/v1/training/live/trigger` | Operator | Run immediate synchronous full-history GPU ensemble training & Next-1/Next-5 update |
| `GET` | `/api/v1/system/status` | Viewer | Inspect managed PIDs, GPU worker status & stop sentinel flag |
| `POST` | `/api/v1/system/stop-all` | Operator | Stop live trainer, background pollers & queued GPU jobs cleanly |
| `POST` | `/api/v1/system/kill` | Admin | Full Kill Switch: halt all background workers, API & UI processes cleanly |
| `POST` | `/api/v1/ingestion/start` | Operator | Start background continuous poller + WebSocket listener |
| `POST` | `/api/v1/ingestion/stop` | Operator | Gracefully stop background poller |
| `POST` | `/api/v1/ingestion/pause` | Operator | Pause polling ticks |
| `POST` | `/api/v1/ingestion/resume` | Operator | Resume paused polling ticks |
| `POST` | `/api/v1/ingestion/reconnect` | Operator | Reset circuit breakers & trigger immediate sync |
| `POST` | `/api/v1/ingestion/sync-now` | Operator | Execute single synchronous ingestion tick |
| `GET` | `/api/v1/records` | Viewer | Query verified historical records with `channel_id`, window (`1h`/`6h`/`12h`/`24h`/`7d`/`30d`/`all`/`custom`), `start_iso`, `end_iso`, `limit` |
| `GET` | `/api/v1/analysis/statistical` | Viewer | Retrospective randomness audit (chi-square uniformity, binomial balance, runs test, Shannon entropy) |
| `GET` | `/api/v1/models/families` | Viewer | List all 22 registered ML/DL/Markov model family specifications & hardware capabilities |
| `GET` | `/api/v1/models` | Viewer | Query persisted artifacts from DuckDB `model_registry` |
| `POST` | `/api/v1/models/benchmark` | Operator | Execute purged chronological holdout benchmark across selected families + record to ledger |
| `GET` | `/api/v1/gpu/status` | Viewer | RTX CUDA / NVML hardware telemetry & priority job queue snapshot |
| `GET` | `/api/v1/training/jobs` | Viewer | List GPU/CPU training & evaluation jobs |
| `POST` | `/api/v1/training/jobs/{job_id}/{action}` | Operator | Control job state (`pause`, `resume`, `cancel`) |
| `GET` | `/api/v1/evaluation/ledger` | Viewer | Query chronological out-of-sample `evaluation_ledger` |
| `GET` | `/api/v1/experiments` | Viewer | Query Optuna / Grid / Random HPO trial records (`experiments`) |
| `GET` | `/api/v1/watchdog` | Viewer | Component circuit-breaker states, heartbeats, operational mode (`NORMAL`/`DEGRADED`/`READ_ONLY`/`EMERGENCY_FALLBACK`) |
| `GET` | `/api/v1/notifications` | Viewer | Query alert history (`unacknowledged_only` filter supported) |
| `POST` | `/api/v1/notifications/{alert_id}/ack` | Operator | Acknowledge alert with actor timestamp |
| `GET` | `/api/v1/parameters` | Viewer | Fetch validated parameter specs (`22` parameters), current values & `parameter_history` |
| `POST` | `/api/v1/parameters` | Admin | Validate & update runtime parameter with immutable audit log |
| `GET` | `/api/v1/backups` | Viewer | List DR backup snapshots & verification status |
| `POST` | `/api/v1/backups/create` | Operator | Create SHA-256 verified DuckDB + Parquet snapshot |
| `POST` | `/api/v1/backups/{backup_id}/verify` | Operator | Execute isolated temporary sandbox restore drill & checksum verification |
