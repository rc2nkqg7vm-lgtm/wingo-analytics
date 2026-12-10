# Operations, Watchdog Circuit Breakers, Notifications & Observability

## Operations & Telemetry Modules
- `operations/watchdog.py` — `ComponentState`, `WatchdogManager` (component registration, heartbeats, consecutive-failure circuit breakers, `NORMAL`/`DEGRADED`/`READ_ONLY`/`EMERGENCY_FALLBACK` modes, dead-man switch, `logs/heartbeat.json`).
- `operations/notifications.py` — `NotificationManager` (deduplicated alerts, escalation tracking, SSRF-validated webhook dispatch, DuckDB `alert_history` persistence & acknowledgments).
- `operations/supervisor.py` — `WinGoSupervisor` (process spawning for `poller`, `api`, and `ui`, non-blocking `next_restart_mono` backoff scheduler, restart rate-limit circuit breaker, scheduled 24h DR backups).
- `operations/process_control.py` — Port release (`free_ports`), PID liveness checks, process registry, and stop sentinel helpers.
- `services/system_monitor.py` — Request counters, latency quantiles (`p50`/`p95`), NVML GPU metrics, and custom Prometheus exposition formatter (`render_prometheus_metrics`, zero external `prometheus-client` runtime dependency).
- `services/mcp_hub.py` — Local DuckDB / API / CUDA / YaarWin source readiness probes cleanly summarizing subsystem states.
- `api/server.py` — FastAPI control & monitoring service exposing `44` app routes including `/health`, `/health/live`, `/health/ready`, `/metrics`, `/api/v1/watchdog`, `/api/v1/notifications`, `/api/v1/telegram/*`, and `/api/v1/public/projection`.
