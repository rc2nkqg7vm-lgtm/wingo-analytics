# Unified Implementation Plan (`IMPLEMENTATION_PLAN.md`)

**Status:** Completed (Stages 0–15 Verified)  
**Verified Environment Snapshot (2026-11-12):**
- **CPU / RAM:** 1 socket, 16 logical cores, 15.42 GiB physical RAM
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB VRAM, Driver `621.14`, PyTorch `2.14.1+cu126`, CUDA `12.6`)
- **Verified GPU Backends:** `torch_cuda=True`, `xgb_cuda=True` (`xgboost 3.4.1`), `catboost_gpu=True` (`catboost 1.2.10`); `lightgbm=4.7.0` built CPU-only (`CPU_ONLY` fallback recorded honestly)
- **Stage 2 Lossless Backup:** `backups/stage2_baseline_20261112_020708/` (SHA-256 verified)
- **Preserved Database Rows:** `raw_imports=113,941`, `import_batches=9,938`, `round_telemetry=1,339`, `records=4,662`, `dataset_meta=2`
- **Baseline Tests:** `142 passed, 4 warnings` (`tests/test_evaluation.py` pandas `NaT` generic-unit DeprecationWarning)

---

## Staged Execution Plan (Stages 4–15)

### Stage 4 — Critical V2 Forensic, Temporal (`F-26`) & Warning Fixes (TDD)
1. Eliminate `pandas` `generic` `NaT` DeprecationWarning in `core/ingest.py` (`pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")`).
2. Add YaarWin 17-digit midnight rollover parsing & advancement helpers (`YYYYMMDD` + `10005` + `0001..2880`, plus `10001` `1..1440`, `10002` `1..480`, `10003` `1..288`) in `core/temporal.py` without breaking existing `test_validation.py` / `test_sequences.py` calendar-boundary tests.
3. Preserve all `database/schema.py` tables non-destructively (remove any legacy destructive `DROP TABLE` on user/telemetry tables during migrations) and prepare additive Schema `3.0.0`.
4. Gate: `pytest tests -q` >= 142 passed, 0 warnings, YaarWin rollover unit tests passing.

### Stage 5 & 6 — Central UTC Time Service, Multi-Source Failover, Persistent Bounded Queue & Restored Poller
1. `time_service/clock.py`: Authoritative UTC reference clock, provider wall-clock timezone normalization (YaarWin IST `+05:30` -> UTC), clock offset, network RTT uncertainty bounds, drift ppm, timestamp hierarchy (`provider_event_time_utc`, `server_response_time_utc`, `receipt_time_utc`, `ingestion_time_utc`, `processing_time_utc`, `evaluation_time_utc`).
2. `ingestion/sources.py`: Source Registry (`yaarwin_30s_primary`, `yaarwin_1m_secondary`, `custom_http_source`, `deterministic_replay_source`), health probes, priority failover, hysteresis/reconnection, cross-source reconciliation metadata.
3. `ingestion/ws_client.py`: Clean `websockets` streaming adapter with strict TLS verification (`verify=True`) and automatic fallback to polling when WebSocket endpoint is absent/unconfigured.
4. `ingestion/queue.py`: Persistent SQLite-backed bounded FIFO queue (configurable `max_items`, `max_age_seconds`, backpressure drop-oldest/reject-new policies, dead-letter tracking, crash-safe `ack`/`nack`, survives Streamlit restarts & DuckDB lock windows).
5. `services/fetcher.py`, `services/__init__.py`, `services/system_monitor.py`, `run_poller.py`, `run_poller.bat`, `poller.bat`: Restore V1 live fetcher/SWR clock/backfill/background thread + standalone poller, strictly `verify=True`, wired into Time Service + Sources + Queue, zero gambling predictors.

### Stage 7 & 9 — GPU Compute Manager, 18 Model Families & Full MLOps Engine
1. `compute/gpu_manager.py`: NVML telemetry, CUDA validation, RTX 3050 4 GiB VRAM-aware dynamic batch sizing, `torch.amp` mixed precision toggle, priority job scheduler (training vs inference, start/stop/pause/resume/cancel, checkpoint paths), automatic CPU fallback with exact executed-device recording.
2. `ml/features.py`, `ml/classical.py`, `ml/deep_models.py`, `ml/anomaly.py`, `ml/registry_models.py`: Build 18 independently testable model families strictly for retrospective historical research, anomaly/regime analysis & representation learning:
   - **13 Classical & Anomaly Families:** Logistic Regression, Random Forest, Extra Trees, SVM (`SVC` with probability/Platt), K-Nearest Neighbors (`KNN`), Decision Tree, Gradient Boosting, Histogram Gradient Boosting, XGBoost (CUDA `device="cuda"` + CPU fallback), LightGBM (`cpu` honest fallback), CatBoost (`GPU` + `CPU` fallback), Isolation Forest, One-Class SVM.
   - **5 Deep Learning PyTorch Families (`cuda` + `cpu` fallback):** TCN Sequence Encoder, Transformer (`RoPE` attention) Sequence Encoder, ResNet Tabular Encoder (`SwiGLU`), Autoencoder (reconstruction anomaly score), Variational Autoencoder / VAE (ELBO/KL anomaly & representation score).
3. Restore `analytics/ml_tiers.py`, `analytics/gpu_models.py`, `analytics/research_audit.py`, `analytics/ml_deep_analyzer.py`, `analytics/predictive_benchmark.py` (strictly retrospective evaluation & walk-forward backtest, excluding future betting predictors) and `run_ml_analysis.py` / `run_ml_analysis.bat` / `ml.bat`.
4. `database/schema.py` Schema `3.0.0` (additive idempotent DDL) & `database/repository.py` (restored `round_telemetry`, parquet snapshot helpers, plus MLOps & Operations CRUD).
5. `mlops/`: `registry.py` (model IDs, versions, code/dataset SHA-256, promotion/rollback), `experiments.py` (Optuna TPE Bayesian + Grid + Random HPO with chronological/purged splits & laptop resource budgets), `evaluation_ledger.py` (persistent metrics, Wilson/bootstrap CIs, calibration ECE/Brier/LogLoss, $N_{\text{eff}}$), `champion_challenger.py`, `shadow_mode.py`, `drift_monitor.py` (PSI, KS, calibration/performance drift + gated retraining trigger).

### Stage 8, 10 & 11 — APIs, Security, Watchdog, Notifications, DR Backups & Control Center UI
1. `operations/`: `auth.py` (PBKDF2/HMAC token auth + RBAC `Admin`/`Operator`/`Viewer` + local-dev guard), `notifications.py` (dedup, cooldown, escalation, webhook/email-ready/in-app ack), `watchdog.py` (component health, self-recovery with retry caps/circuit breakers, `NORMAL`/`DEGRADED`/`READ_ONLY`/`EMERGENCY_FALLBACK` modes), `backup_dr.py` (checksummed ZIP/DuckDB/Parquet backups + automated integrity & restore verification), `parameters.py` (central validated Parameter Registry + `parameter_history` audit trail).
2. `api/server.py`: FastAPI REST/OpenAPI `/api/v1/*` + `/health/live`, `/health/ready`, `/metrics` (Prometheus text exposition), rate-limit guard, RBAC enforcement.
3. `dashboard/` & `app.py`: Unified Control Center (Live Feed & Sync Controls, Exploratory & Statistical Audit, `1h`/`6h`/`12h`/`24h`/`7d`/`30d`/Custom verified-data windows, 18-Family ML/DL & HPO Control Center, Calibration & $N_{\text{eff}}$ Research Audit, Central Parameter Manager, Watchdog/Notifications/DR Admin tab).
4. Cross-platform persistence templates: `start_platform.bat`, `start_platform.sh`, `scripts/windows/install_task_scheduler.ps1`, `scripts/linux/wingo-poller.service`, `scripts/linux/wingo-api.service`.

### Stage 12, 13, 14 & 15 — Hyper-Optimization, CI/CD, Complete Testing & 22-Doc Deliverables
1. Profile & optimize hot paths (`§42` latency budgets verified by automated benchmark test) + update `.github/workflows/ci.yml`, `requirements.txt`, `requirements.lock`, `pyproject.toml`, `Dockerfile`, `docker-compose.yml`.
2. Execute full test suite (`pytest`, `hypothesis`, security, GPU/CPU, failover, queue crash-recovery, DR restore, performance benchmark, `ruff` lint/format).
3. Author and cross-verify all **22** required Markdown deliverables directly in the repository root.
