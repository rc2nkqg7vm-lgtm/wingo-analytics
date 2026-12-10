# Unified Streamlit Command Center & Parameter Management

## Command Center Modules
- `app.py` — Streamlit workspace switcher (`workspace_nav`, `gpu_mode_select`, Markov settings, live-only `source_mode_radio`, IST `time_window_select`, Stop All Processes, Kill Switch, and `WINGO_REQUIRE_CF_ACCESS` Cloudflare Zero Trust origin enforcement).
- `dashboard/live_home.py` — Synchronized IST Clock & YaarWin 30s countdown (`@st.fragment(run_every=2)`), AI/GPU training deck, Next-1 & Next-5 Horizon Calls, GPU Live Statistical Report, Settled IST Draws, and Website/API Keys console.
- `dashboard/live_feed.py` — Multi-source live YaarWin ingestion, failover health, and IST ring buffer.
- `dashboard/model_benchmark_view.py` — 24-family ML/DL/Markov chronological holdout benchmark & MLOps registry.
- `dashboard/parameters_view.py` — Validated runtime parameter console (`22` specs) with CPU-only LightGBM hardware note.
- `dashboard/operations_view.py` — Alerts, DR backups, RBAC management, Process Monitor & Kill Switch.
- Statistical Research views: `dashboard/overview.py`, `dashboard/distributions.py`, `dashboard/trend_chart.py`, `dashboard/sequences.py`, `dashboard/temporal.py`, `dashboard/research_views.py`, `dashboard/holdout_view.py`, `dashboard/data_quality.py`, `dashboard/dataset_management.py`, `dashboard/exports.py`.
- Remote Edge Companion (`cloudflare/wingo-web/`): Serves the anonymous public live Next-1 summary from Workers KV, viewer watchlist, and role-gated (`owner`/`admin`/`operator`) Live AI Command Home & Statistical Research pages over the hardened Cloudflare Tunnel.

## Command Navigation Architecture (`app.py`)
- `workspace_nav` views: Live AI Command Home (`cockpit`, `bead_road`, `calibration`, `gpu_radar`, `strategy`), Statistical Research (`10` horizontal sub-views), Live Feed & Sources, 24-Model AI & GPU Lab, Parameters & Tuning, Operations & Kill Switch.
- Verified **IST (`UTC+05:30`)** Time Window filter (`all`, `1h`, `6h`, `12h`, `24h`, `7d`, `30d`, `custom`).
- Live-Only Signal Input (`Live DuckDB + YaarWin Sync`, `Upload Historical CSV / Excel / Parquet`).

## Live Tunable `PARAMETER_SPECS` (22 Parameters)

| Group | Key | Type | Default | Bounds / Choices | Retrain | Description |
|---|---|---|---|---|---|---|
| `ingestion` | `poll_interval_s` | `float` | `30.0` | `1.0`..`3600.0` | `False` | Primary API polling cadence (seconds) |
| `ingestion` | `queue_max_items` | `int` | `10000` | `100`..`500000` | `False` | Persistent ingestion queue capacity |
| `ingestion` | `overflow_policy` | `str` | `drop_oldest` | `('drop_oldest', 'reject_new')` | `False` | Bounded queue backpressure policy |
| `time_service` | `drift_alert_ms` | `float` | `5000.0` | `250.0`..`60000.0` | `False` | Server vs UTC clock drift alert threshold (ms) |
| `compute` | `prefer_gpu` | `bool` | `True` | - | `False` | Prefer RTX CUDA execution when available |
| `compute` | `max_vram_fraction` | `float` | `0.78` | `0.25`..`0.95` | `False` | Maximum GPU VRAM allocation fraction |
| `mlops` | `calibration_method` | `str` | `temperature` | `('temperature', 'platt', 'isotonic', 'none')` | `True` | OOF probability calibration strategy |
| `mlops` | `purge_gap` | `int` | `5` | `1`..`50` | `True` | Chronological CV purge gap between train/cal/eval |
| `mlops` | `drift_psi_threshold` | `float` | `0.2` | `0.05`..`1.0` | `False` | Population Stability Index drift trigger |
| `mlops` | `retrain_cooldown_s` | `float` | `600.0` | `30.0`..`86400.0` | `False` | Minimum cooldown between drift-triggered retrains |
| `mlops` | `hpo_max_trials` | `int` | `6` | `1`..`32` | `False` | Maximum HPO trials per run |
| `mlops` | `gpu_mode` | `str` | `default` | `('default', 'pro', 'high_performance')` | `True` | GPU/ML scale tier |
| `mlops` | `auto_train_live` | `bool` | `True` | - | `False` | Continuously retrain ensemble on new live draws |
| `mlops` | `markov_max_order` | `int` | `5` | `1`..`7` | `True` | Maximum Markov Chain context order (lags 1..K) |
| `mlops` | `markov_alpha` | `float` | `1.25` | `0.05`..`25.0` | `True` | Multi-parameter Markov Dirichlet smoothing prior (alpha) |
| `mlops` | `markov_decay_halflife` | `int` | `600` | `50`..`20000` | `True` | Recency exponential decay half-life in draws |
| `mlops` | `markov_temperature` | `float` | `1.0` | `0.3`..`4.0` | `True` | Markov probability calibration softmax temperature |
| `operations` | `alert_cooldown_s` | `float` | `120.0` | `5.0`..`3600.0` | `False` | Notification deduplication cooldown (seconds) |
| `operations` | `auth_required` | `bool` | `False` | - | `False` | Require RBAC credentials on control actions |
| `operations` | `target_website` | `str` | `https://yaarwin1.com/...` | `http/https` public URL | `False` | Primary live WinGo website URL (SSRF-validated) |
| `operations` | `api_endpoint_url` | `str` | `https://api.yaarwapi62in.com/api/webapi` | `http/https` public URL | `False` | Primary live WinGo upstream REST API endpoint (SSRF-validated) |
| `operations` | `custom_api_key_header` | `str` | `X-API-Key` | - | `False` | Header name for optional external API key auth |

Updates require RBAC Admin permission when auth is enabled (or always when `WINGO_PUBLIC_HARDENED=1`) and append audit entries to `parameter_history` and `audit_events`.
