# Project Status — WinGo Analytics Platform (`3.0.0`)

**Status:** Core Ingestion, DuckDB Persistence, 24-Family ML/DL Stack, FastAPI/UI Control Center & Cloudflare Edge Gateway Verified.

## Subsystem Status Matrix
| Area | Status | Implementation & Verification Notes |
|---|---|---|
| Live Ingestion, WS & Failover | Complete | Live-only `MultiSourceIngestionManager` (`include_simulation_fallback=False`), `ws_client.py` (`wss://` validated), SQLite WAL queue (`ingestion/queue.py`), `run_poller.py` |
| Synchronized IST Clock & Window | Complete | `Asia/Kolkata (+05:30)` presentation (`IST_DISPLAY_LABEL`), sorted HTTP RTT calibration & `UTC` canonical persistence |
| DuckDB Schema & Test Isolation | Complete | `15` active tables + `_archived_legacy_predictions_log`, `WINGO_DB_PATH` honoring, advisory `ipc_lock` fallback safety |
| GPU & CUDA Acceleration | Complete | CUDA/NVML probing (`compute/gpu_manager.py`), PyTorch AMP/RoPE caching, `XGBoostCUDAWrapper`, `CatBoost` GPU, `LightGBM` honest CPU fallback, CUDA OOM CPU fallback |
| 24 ML / DL / Markov Families | Complete | Classical, GBDTs, heuristic Anomaly adapters (`isolation_forest`, `one_class_svm`, `deep_autoencoder`, `deep_vae`), ResNet/TCN/RoPE/BiLSTM/MLP-Mixer/MultiTask/TFGated/KAN-ODE + `MultiParamMarkovModel`, `TensorMarkov5D`, `WinGoRegimeHMM` |
| Live Next-1..Next-5 Forecasting | Complete | `LivePredictionEngine` (`purge_gap=5` holdout evaluation), `SplitConformalClassifier`, `SniperParetoGate` (`STANDBY / 0u` circuit breaker), `compute_dual_leg_hedge` |
| MLOps & Governance | Complete | Optuna/Grid/Random HPO, `EvaluationLedger` wired to CLI & API, Champion/Challenger promotion gates, `22` validated `PARAMETER_SPECS`, DR backups with corrupt-DB salvage |
| Process Supervisor & Health | Complete | `operations/supervisor.py` manages UI (`8501`), API (`8000`), Poller (`30s`) with non-blocking backoff & 24h scheduled backups; `scripts/health_check.py` CLI |
| Cloudflare Edge & Firebase Auth | Complete | `cloudflare/wingo-web/` Worker + SPA: KV public signal snapshot, Turnstile, Firebase RS256 session cookies, CSRF origin guard, SHA-384 SRI & CSP v3 |
| Security & Sanitization | Complete | OWASP formula sanitization (`exports/csv_export.py`), tunnel-secret IP gating (`api/server.py`), SSRF validation (`operations/parameters.py`), HTML/LaTeX escaping |
| Verification | Verified | `ruff check .` clean; `pytest tests --tb=short -q` (`305 passed, 0 failed`); Cloudflare `typecheck` (`0` errors), `vp test` (`12 passed`), `cf build` SRI check |

## Known Limitations
- Upstream live YaarWin ingestion requires outbound connectivity to third-party endpoints.
- Telegram broadcast tests and Cloudflare Worker runtime tests mock network/JWKS calls cleanly in CI; live operator delivery requires configuring tokens in `.env` / Worker Secrets.
- Docker Compose GPU runtime and remote Cloudflare deployment depend on local Docker NVIDIA runtime / authenticated `cf` CLI environment.
