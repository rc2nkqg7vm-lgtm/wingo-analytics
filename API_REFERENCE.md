# FastAPI Monitoring, Control & Research API Reference (`API_REFERENCE.md`)

**Module:** [`api/server.py`](api/server.py) (`create_app`, `app`) | **OpenAPI Schema:** `/docs`, `/openapi.json` (disabled or blocked behind edge gateway in public hardening mode)

---

## 1. Security, Headers, Tunnel Trust & Rate Limiting

- **Correlation Tracing:** Every response includes `X-Correlation-ID` (propagated from valid incoming headers or generated per request).
- **Security Headers:** All responses, including early `403`/`429` middleware rejections, attach `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Cache-Control: no-store`, `Referrer-Policy`, and `Permissions-Policy`.
- **Rate Limiting (`_SlidingRateLimiter`):** Enforces per-client IP 60-second sliding quotas (`HTTP 429` + `Retry-After: 60`; `/health*` exempt). Client IP resolves from `CF-Connecting-IP` only when the request passes tunnel secret verification (`X-WinGo-Tunnel-Secret`) or arrives from a trusted loopback client when `WINGO_PUBLIC_HARDENED` is disabled.
- **RBAC Auth (`operations/auth.py`):** Accepts `Authorization: Bearer <token>` or `X-API-Key: <token>`. Roles follow `Viewer (1) < Operator (2) < Admin (3)`. When `WINGO_PUBLIC_HARDENED=1` or `WINGO_REQUIRE_TUNNEL_SECRET=1`, remote proxy traffic cannot bypass auth via loopback headers; local `/metrics` remains readable on loopback for Prometheus scrapers.
- **IST Display Standard:** Time and forecast responses include `timezone: "IST (UTC+05:30)"` alongside UTC audit fields.
- **Calibration Context:** Live Next-1/Next-5 projections under `/api/v1/forecast/live` and `/api/v1/public/projection` report holdout accuracy, Brier/ECE metrics, and the `50%` Binary / `10%` Digit random-walk null baselines.

---

## 2. Endpoints Inventory (44 Registered App Routes)

| Method | Path | Role | Purpose |
|---|---|---|---|
| `GET` | `/health` | Public | Summary health check returning DuckDB & operational readiness |
| `GET` | `/health/live` | Public | Liveness probe with UTC & IST timestamps |
| `GET` | `/health/ready` | Public | DuckDB connectivity, row count, IST timestamp & `WatchdogManager` mode (`503` if unready) |
| `GET` | `/metrics` | Public (Loopback/Auth) | Prometheus text format metrics (`services/system_monitor.py`) |
| `GET` | `/api/v1/public/projection` | Viewer | Sanitized schema v1 summary snapshot used by `services/edge_publisher.py` |
| `GET` | `/api/v1/feed` | Viewer | Live fetcher status, recent ring buffer draws, host system snapshot |
| `GET` | `/api/v1/sources` | Viewer | Multi-source failover registry health & WebSocket status |
| `GET` | `/api/v1/time` | Viewer | Synchronized IST (`+05:30`) & UTC clock calibration snapshot (offset ms, RTT uncertainty ms, drift ppm) |
| `GET` | `/api/v1/forecast/live` | Viewer | Next-1 & Next-5 calibrated predictions (Size, Color, Digit `0–9`, Kelly sizing, conformal gate, holdout basis) |
| `GET` | `/api/v1/training/live/status` | Viewer | Continuous live trainer & managed process telemetry (`IST`) |
| `POST` | `/api/v1/training/live/start` | Operator | Start continuous GPU/CPU training loop (`default` / `pro` / `high_performance`) |
| `POST` | `/api/v1/training/live/stop` | Operator | Gracefully stop continuous live trainer |
| `POST` | `/api/v1/training/live/trigger` | Operator | Run immediate synchronous full-history ensemble training & Next-1/Next-5 update |
| `GET` | `/api/v1/system/status` | Viewer | Inspect managed PIDs, GPU worker status & stop sentinel flag |
| `POST` | `/api/v1/system/stop-all` | Operator | Stop live trainer, background pollers & queued GPU jobs cleanly |
| `POST` | `/api/v1/system/kill` | Admin | Full Kill Switch (audit-logged): halt background workers, API & UI processes cleanly |
| `POST` | `/api/v1/ingestion/start` | Operator | Start background continuous poller + WebSocket listener |
| `POST` | `/api/v1/ingestion/stop` | Operator | Gracefully stop background poller |
| `POST` | `/api/v1/ingestion/pause` | Operator | Pause polling ticks |
| `POST` | `/api/v1/ingestion/resume` | Operator | Resume paused polling ticks |
| `POST` | `/api/v1/ingestion/reconnect` | Operator | Reset circuit breakers & trigger immediate sync |
| `POST` | `/api/v1/ingestion/sync-now` | Operator | Execute single synchronous ingestion tick |
| `GET` | `/api/v1/records` | Viewer | Query verified historical records (`channel_id`, window `1h`/`6h`/`12h`/`24h`/`7d`/`30d`/`all`/`custom`, `limit`) |
| `GET` | `/api/v1/analysis/statistical` | Viewer | Retrospective randomness audit (chi-square uniformity, binomial balance, runs test, Shannon entropy) |
| `GET` | `/api/v1/models/families` | Viewer | List all `24` registered `MODEL_CATALOG` family specifications & hardware capabilities |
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
| `GET` | `/api/v1/telegram/status` | Viewer | Return Telegram dispatcher configuration and live bot runtime state |
| `POST` | `/api/v1/telegram/toggle` | Operator | Enable or disable live Telegram sniper signal broadcasting |
| `POST` | `/api/v1/telegram/mode` | Operator | Update Telegram dispatch/bot delivery mode settings |
| `POST` | `/api/v1/telegram/test` | Operator | Trigger a verified test alert message through `AlertDispatcher` |
| `GET` | `/api/v1/parameters` | Viewer | Fetch validated parameter specs (`22` parameters), current values & `parameter_history` |
| `POST` | `/api/v1/parameters` | Admin | Validate & update runtime parameter with immutable audit log (`SSRF`-checked URLs) |
| `GET` | `/api/v1/backups` | Viewer | List DR backup snapshots & verification status |
| `POST` | `/api/v1/backups/create` | Operator | Create SHA-256 verified DuckDB + Parquet snapshot |
| `POST` | `/api/v1/backups/{backup_id}/verify` | Operator | Execute isolated temporary sandbox restore drill & checksum verification |
