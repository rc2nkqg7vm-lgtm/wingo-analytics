# Changelog

All notable changes to WinGo Analytics are documented in this file.

## [3.0.0] - 2026-12-10

### Added
- **Live Ingestion & Failover (`ingestion/`, `run_poller.py`, `poller.bat`):** Multi-source HTTP/WebSocket polling targeting YaarWin (`WinGo_30S`), failover manager, and SQLite WAL persistent queue (`ingestion/queue.py`).
- **UTC/IST Time Service (`time_service/clock.py`):** Deterministic `Asia/Kolkata (+05:30)` -> `UTC` normalization, HTTP clock skew tracking, and ISO/epoch timestamp parsing.
- **24-Family ML/DL & GPU Compute Stack (`compute/`, `ml/`, `analytics/`):** RTX CUDA probing (`nvidia-ml-py`), `XGBoostCUDAWrapper`, PyTorch ResNet/TCN/RoPE Transformer/BiLSTM-Attention/MLP-Mixer/MultiTask/TFGated/KAN-ODE/Autoencoder/VAE models, `MODEL_CATALOG` (`24` families), `TensorMarkov5D`, `WinGoRegimeHMM`, `SplitConformalClassifier`, and `N_eff` research audit metrics.
- **MLOps Governance (`mlops/`):** Optuna/Grid/Random HPO, immutable `evaluation_ledger`, `model_registry` Champion/Challenger/Rollback lifecycle (archiving prior champions cleanly), passive Shadow mode, and PSI/KS/ECE drift monitoring.
- **Operations, Telegram & FastAPI (`operations/`, `api/`, `services/`):** `22` live `PARAMETER_SPECS`, RBAC (`users_rbac`), `WatchdogManager`, `BackupDRManager` SHA-256 checkpoints with corrupt-DB salvage before restore, `WinGoSupervisor` non-blocking restart scheduling, Telegram alert dispatcher + `/on`/`/off`/`/status`/`/signal` bot, and FastAPI REST (`44` app routes) including `/health*`, `/metrics`, `/api/v1/telegram/*`, and `/api/v1/public/projection`.
- **Cloudflare Worker Edge Gateway (`cloudflare/wingo-web/`, `services/edge_publisher.py`):** Self-hosted React/Vite SPA with SHA-384 SRI, strict nonced CSP v3, Turnstile CAPTCHA, Firebase JWT session cookies (`owner`/`admin`/`operator`/`viewer`), KV public signal snapshots via timestamped HMAC, and tunnel-secret protected admin proxying.

### Fixed
- **Runtime Path & Lock Safety:** Honored `WINGO_DB_PATH` consistently across `database/connection.py`, anchored `data/` defaults to `PROJECT_ROOT`, serialized RO→RW DuckDB configuration fallbacks under `ipc_lock`, and eliminated live DB contamination during `pytest`.
- **Causal & Security Hardening:** Fixed CSV/HTML/LaTeX sanitization gaps, prevented tunnel IP/loopback impersonation in `api/server.py`, enforced SSRF URL validation in `operations/parameters.py`, added `purge_gap=5` in `LivePredictionEngine.fit_all`, vectorized `EntropyAuditor.approximate_entropy`, handled legacy v1 DuckDB migrations lacking `big_small`, and separated runtime dependencies from `requirements-dev.txt`.
