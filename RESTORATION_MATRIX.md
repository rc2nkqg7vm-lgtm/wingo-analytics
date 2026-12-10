# V1→V3 Restoration & Audit Reconciliation Matrix (`RESTORATION_MATRIX.md`)

Tracks how legacy V1 components were audited, repaired, and integrated alongside V2 research modules and current calibrated forecasting features.

---

## 1. Security, Reliability & Governance Evolutions

| Domain | Legacy / Pre-Audit State | Current Verified Behavior | Primary Module(s) |
|---|---|---|---|
| **TLS Verification** | `verify=False` / `ssl.CERT_NONE` patterns in V1 scrapers | Enforced `verify=True` everywhere, verified via static AST check in `tests/test_stage14_security_properties.py` | `services/fetcher.py`, `ingestion/ws_client.py` |
| **17-Digit Rollover (`F-26`)** | Naive `+1` arithmetic broke across `2880 -> 0001` | Channel-aware `yaarwin_period_distance` and `advance_yaarwin_period` handle midnight rollovers deterministically | `core/temporal.py` |
| **Loopback / Tunnel Auth** | `127.0.0.1` bypass allowed remote tunneled traffic to appear local-admin | `WINGO_PUBLIC_HARDENED` & `X-WinGo-Tunnel-Secret` verification required for proxy trust and `CF-Connecting-IP` extraction | `api/server.py`, `app.py` |
| **Live Signal & Forecasting** | Uncalibrated V1 wagering helpers with no holdout disclosure | Unified `LivePredictionEngine` (`fit_all` with `purge_gap=5`), `SplitConformalClassifier`, `SniperParetoGate` (`STANDBY / 0u` circuit breaker), and explicit `50%`/`10%` Null baselines | `ml/live_predictor.py`, `ml/conformal.py`, `ml/sniper_gate.py` |
| **Simulation Boundary** | Synthetic draws could mix into live views | `synthetic_rng` excluded unless explicitly selected in CLI/tests (`include_simulation_fallback=False`) | `services/fetcher.py`, `database/repository.py` |

---

## 2. Subsystem Consolidation Matrix

| Domain | Modules | Notes |
|---|---|---|
| **Ingestion & Edge Sync** | `ingestion/{sources,queue,ws_client}.py`, `services/{fetcher,edge_publisher}.py`, `run_poller.py` | Multi-source failover, SQLite WAL persistent queue, strict `wss://`, HMAC edge snapshot push |
| **DuckDB Persistence** | `database/{schema,connection,repository}.py` | `WINGO_DB_PATH` runtime routing, advisory IPC locking, 15 active tables + non-destructive v1 migrations (`_archived_legacy_predictions_log`, derived `big_small`) |
| **24-Family ML/DL & Compute** | `ml/*`, `analytics/*`, `compute/*` | 24 `MODEL_CATALOG` families + `TensorMarkov5D` + `WinGoRegimeHMM` + RTX CUDA / CPU OOM fallback |
| **MLOps & Evaluation** | `mlops/*`, `evaluation/*` | Optuna/Grid/Random HPO, `EvaluationLedger` (wired to API & CLI), Champion/Challenger promotion gates, PSI/KS drift checks |
| **API, UI & Cloudflare Edge** | `api/server.py`, `dashboard/*`, `cloudflare/wingo-web/` | `44` FastAPI routes, Streamlit sub-views, React/Worker edge gateway with Turnstile, Firebase Auth, KV isolation & SHA-384 SRI |
