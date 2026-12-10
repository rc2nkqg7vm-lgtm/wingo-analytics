# Unified Implementation Plan & Evolution Summary (`IMPLEMENTATION_PLAN.md`)

**Baseline V3 Implementation:** Stages 0–15  
**Subsequent Additions & Engineering Audit:** Extended `MODEL_CATALOG` from 18 to `24` families, added `LivePredictionEngine` (`Next-1`..`Next-5`, Split Conformal gate, Dual-Leg Hedging), `22` `PARAMETER_SPECS`, `44` FastAPI routes, `cloudflare/wingo-web` Edge Gateway, and the 6-phase Engineering Audit & Refactoring pass.

---

## Original Staged Build Plan (Stages 4–15)

### Stage 4 — Forensic, Temporal (`F-26`) & Warning Fixes
1. Fix pandas `NaT` dtype warnings in `core/ingest.py`.
2. Implement YaarWin 17-digit midnight rollover ordering and advancement (`10005` `0001..2880`, plus `10001`/`10002`/`10003`) in `core/temporal.py`.
3. Add non-destructive DuckDB migrations in `database/schema.py` preserving legacy data (`_archived_legacy_predictions_log`).

### Stage 5 & 6 — Central UTC/IST Time Service, Multi-Source Failover, Persistent Bounded Queue & Poller
1. `time_service/clock.py`: UTC reference calibration, `Asia/Kolkata (+05:30)` normalization, clock offset, RTT uncertainty, and drift estimation.
2. `ingestion/sources.py`, `ingestion/ws_client.py`, `ingestion/queue.py`: Source priority failover, strict TLS (`verify=True`) WebSocket client with polling fallback, and SQLite WAL bounded FIFO queue.
3. `services/fetcher.py`, `services/system_monitor.py`, `run_poller.py`: Single-flight SWR clock caching, backfill, thread-safe ring buffer, and Prometheus text exposition.

### Stage 7 & 9 — GPU Compute, Unified Model Catalog & MLOps
1. `compute/gpu_manager.py`, `compute/cuda_graphs.py`, `compute/shm_ring_buffer.py`: NVML telemetry, VRAM probing, priority job worker, and CPU fallback.
2. `ml/*` & `analytics/*`: Expanded from the initial 18-family suite to all `24` `MODEL_CATALOG` families plus `TensorMarkov5D`, `WinGoRegimeHMM`, `KAN_ODE_MultiTaskModel`, and `SplitConformalClassifier`.
3. `mlops/*`: Model registry, Optuna/Grid/Random HPO, `evaluation_ledger`, Champion/Challenger promotion gates, Shadow scoring, and PSI/KS drift checks.

### Stage 8, 10 & 11 — APIs, Security, Watchdog, Notifications, DR Backups & UI
1. `operations/*`: RBAC (`Admin`/`Operator`/`Viewer`), SSRF-checked parameters (`22` specs), deduplicated alerts, Watchdog circuit breakers, SHA-256 DR backups, and managed process supervisor.
2. `api/server.py` & `dashboard/*`: FastAPI server (`44` app routes) and modular Streamlit workspace (`app.py`).
3. `cloudflare/wingo-web/` & `services/edge_publisher.py`: Cloudflare Worker + React SPA separating anonymous edge KV reads from authenticated operator/admin tunnel controls.

### Stage 12–15 & Engineering Audit
1. Performance profiling (`tests/test_stage12_performance.py`), Hypothesis property invariants (`tests/test_stage14_security_properties.py`), CI workflow (`.github/workflows/ci.yml`), containers (`Dockerfile`, `docker-compose*.yml`), and separated dev dependencies (`requirements-dev.txt`).
2. Full repository engineering audit: test DB/path isolation (`WINGO_DB_PATH`), tunnel security & CORS/XSS/CSV/LaTeX fixes, DuckDB batching & lock ordering, ML causal purge-gap alignment, hardware honesty, and synchronized maintenance of all `25` root `.md` files.
