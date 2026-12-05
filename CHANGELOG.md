# Changelog

All notable changes to WinGo Analytics are documented in this file.

## [3.0.0] - 2026-11-12

### Added
- **Live Ingestion & Failover (`ingestion/`, `run_poller.py`, `poller.bat`):** Multi-source HTTP/WebSocket polling targeting YaarWin (`WinGo_30S`), failover manager, and SQLite WAL persistent queue (`ingestion/queue.py`).
- **UTC Time Service (`time_service/clock.py`):** Deterministic `Asia/Kolkata (+05:30)` -> `UTC` normalization, HTTP clock skew tracking, and ISO/epoch timestamp parsing.
- **GPU & 18-Family ML/DL Stack (`compute/`, `ml/`, `analytics/`):** RTX 3050 CUDA probing (`nvidia-ml-py`), `XGBoostCUDAWrapper`, PyTorch ResNet/TCN/Transformer/Autoencoder/VAE classifiers, `MODEL_CATALOG`, and `N_eff` research audit metrics.
- **MLOps Governance (`mlops/`):** Optuna/Grid/Random HPO, immutable `evaluation_ledger`, `model_registry` Champion/Challenger/Rollback lifecycle, passive Shadow mode, and PSI/KS/ECE drift monitoring.
- **Operations & FastAPI (`operations/`, `api/`):** 13 live `PARAMETER_SPECS`, RBAC (`users_rbac`), `WatchdogManager`, `BackupDRManager` SHA-256 checkpoints, audit log, and FastAPI REST + `/health/live`, `/health/ready`, `/metrics`.
- **Unified Streamlit Control Center (`app.py`, `dashboard/`):** Added `platform_mode` switcher & verified UTC time window filter while preserving V2 offline research tabs.
- **DevOps, Packaging & Security (`tests/`, `.github/workflows/ci.yml`):** Performance latency tests, Hypothesis property tests, AST `verify=True` scan, Dockerfile/Compose, Task Scheduler/systemd templates, and `requirements.lock` (`90` pinned packages).

### Fixed
- **F-26:** 17-digit period midnight rollover ordering and channel isolation.
- **DL & Calibration Fixes:** `_TorchBaseClassifier.fit` feature sizing (`X_arr.shape[-1]`), `TCNSequenceClassifier` / `TransformerSequenceClassifier` `predict_proba`, `MultiTaskDigitAdapter.predict` tensor fix, `XGBoostCUDAWrapper` CPU inference safety, `svm` `CalibratedClassifierCV`, and `len(X_cal) >= 12` guard.
- **Time Parsing:** `_to_utc_ts` hardened for ISO-8601 strings alongside numeric epoch values.
