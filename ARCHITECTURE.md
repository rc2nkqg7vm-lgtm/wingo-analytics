# Platform Architecture (`ARCHITECTURE.md`)

**Version:** `3.0.0` | **Platform:** WinGo Analytics Unified Research, Ingestion, GPU/ML & MLOps Platform

---

## 1. End-to-End Layered System Architecture

WinGo Analytics unifies continuous real-time ingestion, UTC time calibration, retrospective mathematical/statistical verification, CUDA-accelerated 18-family ML/DL research benchmarking, MLOps lifecycle tracking, REST monitoring APIs, operations watchdog controls, and a Streamlit control center:

```
External Sources (YaarWin REST / Custom HTTP / WebSocket / Replay / File Upload)
        │
        ▼ (Strict TLS verify=True · Circuit Breaker · Multi-Source Failover)
  [ingestion/sources.py · ingestion/ws_client.py · services/fetcher.py]
        │  ├── Clock offset / RTT uncertainty -> [time_service/clock.py]
        │  └── DB lock / offline buffer       -> [ingestion/queue.py (SQLite WAL)]
        ▼
  [core/ingest.py · core/validation.py · core/temporal.py]
        │  └── YaarWin 17-digit midnight rollover + IST(+05:30)->UTC + validation
        ▼
  [database/schema.py · database/repository.py · database/connection.py]
        │  ├── DuckDB: records, raw_imports, import_batches, round_telemetry, record_revisions
        │  ├── Schema 3.0.0: model_registry, experiments, evaluation_ledger, parameter_history, ...
        │  └── Atomic Parquet snapshot mirror (data/parquet/*.parquet)
        ├───────────────────────────────────────────────────────────┐
        ▼                                                           ▼
  [Statistical Audit Engine]                         [18-Family ML/DL & MLOps Engine]
  core/analysis.py, analytics/*                      compute/gpu_manager.py · ml/* · mlops/*
  evaluation/holdout.py, stability.py                analytics/gpu_models.py, research_audit.py
        │                                                           │
        └───────────────────────────┬───────────────────────────────┘
                                    ▼
        [api/server.py (FastAPI :8000)]   [app.py + dashboard/* (Streamlit :8501)]
        [operations/: auth, parameters, watchdog, notifications, backup_dr]
```

---

## 2. Core Design Guarantees

1. **Governance & Non-Prediction Boundary (`§17` / `§30`):** Every ML/DL model, HPO study, calibration step, and evaluation ledger entry is strictly retrospective on finalized chronological holdout splits with purge gaps (`cal_start = train_end + purge_gap`). Zero next-round betting predictors or wagering signal endpoints exist in API or UI layers.
2. **Thread & Multi-Process Safety:**
   - Single-flight SWR clock caching and thread-safe locks in [`WinGoDataFetcher`](services/fetcher.py).
   - Persistent SQLite WAL FIFO queue ([`PersistentBoundedQueue`](ingestion/queue.py)) buffers ingested batches across DuckDB write-lock contention and restarts.
   - Short-lived scoped connections via [`scoped_connection`](database/connection.py).
3. **Hardware-Honest Compute:** [`GPUComputeManager`](compute/gpu_manager.py) probes real NVML, PyTorch CUDA (`cuda:0`), XGBoost CUDA, CatBoost GPU, and LightGBM CPU-only wheel capabilities, logging actual `device_executed` and explicit `fallback_reason` strings on every run.
