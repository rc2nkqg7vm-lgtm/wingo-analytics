# Platform Architecture (`ARCHITECTURE.md`)

**Version:** `3.0.0` | **Platform:** WinGo Analytics Ingestion, Statistical Audit, 24-Family ML/DL & Cloudflare Edge Platform

---

## 1. End-to-End Layered System Architecture

WinGo Analytics pairs a local Python ingestion, GPU training, statistical research, and operations runtime with an optional Cloudflare Workers edge gateway (`cloudflare/wingo-web`) for hardened remote access:

```
External Sources (YaarWin REST / Custom HTTP / WebSocket / File Upload)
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
        │  ├── MLOps/Ops tables: model_registry, experiments, evaluation_ledger, parameter_history, ...
        │  └── Atomic Parquet snapshot mirror (data/parquet/*.parquet)
        ├───────────────────────────────────────────────────────────┐
        ▼                                                           ▼
  [Statistical & Cryptanalysis Engine]               [24-Family ML/DL & Live Engine]
  core/analysis.py, analytics/*                      compute/gpu_manager.py · ml/* · mlops/*
  evaluation/holdout.py, stability.py                ml/live_predictor.py, kan_ode.py, conformal.py
        │                                                           │
        └───────────────────────────┬───────────────────────────────┘
                                    ▼
        [api/server.py (FastAPI :8000)]   [app.py + dashboard/* (Streamlit :8501)]
        [services/edge_publisher.py (HMAC Push)] ---> [cloudflare/wingo-web (Edge Worker + KV + SPA)]
```

---

## 2. Core Design Guarantees

1. **Out-of-Sample Calibration & Honest Baselines:** All chronological benchmarks in `ml/registry_models.py`, `evaluation/holdout.py`, and `ml/live_predictor.py` (`fit_all`) insert a non-overlapping purge gap between training, calibration, and evaluation slices. Live Next-1..Next-5 projections always expose holdout accuracy, Brier/ECE calibration scores, and coin-flip (`50%` binary / `10%` digit) null baselines, defaulting to `STANDBY / 0u` when conformal uncertainty or bankroll circuit-breaker limits trip.
2. **Thread & Multi-Process Concurrency:**
   - Single-flight clock coalescing and lock-protected ring buffers in [`WinGoDataFetcher`](services/fetcher.py).
   - Persistent SQLite WAL FIFO queue ([`PersistentBoundedQueue`](ingestion/queue.py)) buffers ingested batches across DuckDB write-lock contention and restarts.
   - Short-lived scoped connections with advisory IPC file locks in [`database/connection.py`](database/connection.py).
3. **Hardware-Honest Compute:** [`GPUComputeManager`](compute/gpu_manager.py) probes NVML, PyTorch CUDA, XGBoost CUDA, CatBoost GPU, and LightGBM CPU-only capabilities, logging actual `device_executed` and explicit `fallback_reason` strings on every job.
4. **Edge Separation:** Public anonymous users on `cloudflare/wingo-web` read pre-published HMAC-signed KV snapshots (`WINGO_PUBLIC_KV`) with zero direct tunnel exposure to the local GPU/DuckDB origin, while privileged operator/admin routes require Turnstile verification, verified Firebase JWT sessions, and optional Cloudflare Zero Trust Access assertions plus shared tunnel secret headers.
