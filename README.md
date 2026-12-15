# WinGo AI, GPU & Statistical Research Command Center

An integrated real-time AI/ML/GPU forecasting, live YaarWin ingestion, Adaptive Multi-Parameter Markov, statistical cryptanalysis, MLOps, and Cloudflare Edge gateway platform (standardized to **IST / `Asia/Kolkata (+05:30)`** presentation with `UTC` audit trails) for **WinGo 30s** draw streams (`0–9` digits, Big/Small partitions, and Red/Green/Violet colour outcomes).

> **Calibration & Capital-Preservation Notice:** Every mathematical engine computes calibrated out-of-sample probabilities against coin-flip (`50%` Size) and uniform (`10%` Digit) random-walk nulls. Whenever entropy exceeds configured ceilings or recent out-of-sample performance trips the bankroll circuit breaker, the platform withholds calls (`STANDBY / 0u`) rather than emitting uncalibrated signals.

---

## Table of Contents

- [1. Platform Capabilities & Architecture](#1-platform-capabilities--architecture)
- [2. Mathematical & Statistical Foundations](#2-mathematical--statistical-foundations)
  - [2.1 Game Encoding & YaarWin Rollover Arithmetic](#21-game-encoding--yaarwin-rollover-arithmetic)
  - [2.2 Variable-Order Adaptive Markov Engine](#22-variable-order-adaptive-markov-engine)
  - [2.3 5-Dimensional Joint Manifold Tensor Markov (`TensorMarkov5D`)](#23-5-dimensional-joint-manifold-tensor-markov-tensormarkov5d)
  - [2.4 3-State Latent Regime Hidden Markov Model (`WinGoRegimeHMM`)](#24-3-state-latent-regime-hidden-markov-model-wingoregimehmm)
  - [2.5 Deep GPU Architectures: Dual-Branch TCN + RoPE Transformer & Chebyshev KAN-ODE](#25-deep-gpu-architectures-dual-branch-tcn--rope-transformer--chebyshev-kan-ode)
  - [2.6 Distribution-Free Split Conformal Prediction Sets](#26-distribution-free-split-conformal-prediction-sets)
  - [2.7 Sniper Pareto Gate, Bankroll Circuit Breaker & Dual-Leg Hedging](#27-sniper-pareto-gate-bankroll-circuit-breaker--dual-leg-hedging)
  - [2.8 Causal Feature Engineering & Purged Chronological Validation](#28-causal-feature-engineering--purged-chronological-validation)
  - [2.9 Statistical Hypothesis Testing, Cryptanalysis, Changepoints & TDA](#29-statistical-hypothesis-testing-cryptanalysis-changepoints--tda)
- [3. Complete 24-Model Catalog](#3-complete-24-model-catalog)
- [4. Repository Structure](#4-repository-structure)
- [5. Quick Start & Operations](#5-quick-start--operations)
- [6. REST API, Edge Gateway & Live Workspaces](#6-rest-api-edge-gateway--live-workspaces)
- [7. Verification, Testing & Linting](#7-verification-testing--linting)
- [8. License](#8-license)

---

## 1. Platform Capabilities & Architecture

```mermaid
flowchart LR
    Src["YaarWin Live API + WebSocket"] --> Q["SQLite WAL Queue<br/>& DrawRingBuffer (500)"]
    Q --> DB["DuckDB v2/v3 + Atomic Parquet<br/>(Advisory IPC Locks, tx_seq, SHA-256)"]
    DB --> Feat["Causal Feature Matrix<br/>(Prior-to-t, Contiguity-Reset)"]
    Feat --> Markov["Multi-Param Markov + 5D Tensor + PPM + HMM"]
    Feat --> Deep["24-Model Stack & CUDA Networks<br/>(TCN + RoPE + KAN-ODE + AE/VAE)"]
    Markov --> Blend["Purged Holdout Blend & OOF Calibration"]
    Deep --> Blend
    Blend --> PAC["Split Conformal PAC Sets<br/>(alpha = 0.10)"]
    PAC --> Gate["Sniper Pareto Gate & Circuit Breaker"]
    Gate --> Forecast["live_forecast_latest.json + Edge HMAC Push"]
    Forecast --> UI["Streamlit Command Center (:8501)"]
    Forecast --> API["FastAPI REST & Metrics (:8000)"]
    Forecast --> CF["Cloudflare Edge Worker + KV (wingo-web)"]
    Forecast --> TG["Telegram Bot & Alert Dispatcher"]
```

- **Live Multi-Source Ingestion & Storage (`services/fetcher.py`, `ingestion/`, `database/`)**:
  - Multi-source HTTP failover (`ingestion/sources.py`), TLS-validated WebSocket client (`ingestion/ws_client.py`), SQLite WAL bounded queue (`ingestion/queue.py`), and in-memory `DrawRingBuffer`.
  - DuckDB schema v2/v3 (`database/schema.py`, 15 active tables) keyed by `(channel_id, period)` with advisory IPC locks (`database/connection.py`), monotonic `tx_seq` revisions, and atomic Parquet mirrors (`database/repository.py`).
  - Synchronized UTC/IST clock calibration tracking RTT uncertainty and clock drift (`time_service/clock.py`).
- **Auto-Refreshing Modular Dashboard (`app.py`, `dashboard/`)**:
  - Linked live workspaces (`?view=cockpit`, `?view=bead_road`, `?view=calibration`, `?view=gpu_radar`, `?view=strategy`) alongside pages for Live Feed, Statistical Research, 24-Model Benchmark Lab, Parameters & Tuning, and Operations & Kill Switch.
- **Operations, RBAC API, DR Backups & Cloudflare Edge (`api/`, `operations/`, `compute/`, `cloudflare/wingo-web/`)**:
  - Supervised multi-process orchestration (`operations/supervisor.py`, `operations/watchdog.py`, `operations/process_control.py`), GPU priority job scheduler with OOM CPU fallback & CUDA Graph helpers (`compute/`), RBAC REST API (`api/server.py`, 44 app routes), validated runtime parameter store (`22` specs), SHA-256 DR backups (`operations/backup_dr.py`), and an isolated Cloudflare Workers edge SPA (`cloudflare/wingo-web`).

---

## 2. Mathematical & Statistical Foundations

### 2.1 Game Encoding & YaarWin Rollover Arithmetic

Each round outcome $d_t \in \{0, 1, \dots, 9\}$ induces two deterministic partitions:

- **Size**: $\text{Size}(d_t) = \text{Big}$ if $d_t \ge 5$, else $\text{Small}$.
- **Colour**:
  - $d_t = 0 \implies \text{Red} \mid \text{Violet}$
  - $d_t = 5 \implies \text{Green} \mid \text{Violet}$
  - $d_t \in \{2, 4, 6, 8\} \implies \text{Red}$
  - $d_t \in \{1, 3, 7, 9\} \implies \text{Green}$

YaarWin 30-second periods follow `YYYYMMDD<series><counter>`, where the daily counter runs $1 \dots 2880$ ($86{,}400 / 30 = 2{,}880$ rounds per IST day). Date-boundary period arithmetic (`yaarwin_period_distance` and `advance_yaarwin_period` in `core/temporal.py`) computes exact distances across midnight rollovers (`...2880 -> <next_day>...0001`).

---

### 2.2 Variable-Order Adaptive Markov Engine

Implemented in [`ml/markov_model.py`](ml/markov_model.py) (`MultiParamMarkovModel`):

1. **Exponential Recency Weighting**: For each transition at draw age $\Delta t \ge 0$ from the end of history and half-life $h$:
   $$w(\Delta t) = 2^{-\Delta t / h}$$

2. **Dirichlet-Smoothed Variable-Order Conditional Distribution**: For context $c_k = (d_{t-k}, \dots, d_{t-1})$ of order $k \in \{0, \dots, K\}$ ($K \le 7$) and Dirichlet concentration $\alpha > 0$:
   $$P_k(d \mid c_k) = \frac{C_k(c_k, d) + \alpha}{\sum_{j=0}^{9} C_k(c_k, j) + 10\alpha}$$

3. **Confidence-Weighted Order Blending & Softmax Temperature**: Orders are weighted by $u_k \propto (k + 1)^{\gamma} \cdot \mathbb{1}[N_k(c_k) > 0]$ where $\gamma$ is `order_power`, fused, and temperature-scaled:
   $$p_i(\tau) = \frac{\exp(\log P(d=i) / \tau)}{\sum_{j=0}^{9} \exp(\log P(d=j) / \tau)}$$

4. **Chapman-Kolmogorov $h$-Step Rollout & Coherent Derived Marginals**: Multi-step digit distributions marginalize coherently via the game rules:
   $$P(\text{Big}) = \sum_{d=5}^{9} P(d), \qquad P(\text{Red}) = \sum_{d \in \{0,2,4,6,8\}} P(d), \qquad P(\text{Green}) = \sum_{d \in \{1,3,5,7,9\}} P(d), \qquad P(\text{Violet}) = P(0) + P(5)$$

Hyperparameters $(\alpha, h, \tau)$ are calibrated causally on trailing slices minimizing out-of-sample log-loss / Brier score.

---

### 2.3 5-Dimensional Joint Manifold Tensor Markov (`TensorMarkov5D`)

Implemented in [`analytics/gpu_models.py`](analytics/gpu_models.py) (`TensorMarkov5D`):

- Encodes discrete state indices across **Digit** ($0\text{–}9$), **Streak Tier** ($\min(3, \max(0, \text{streak}-1)) \in \{0..3\}$), and **Omission Tier** ($\min(3, \text{omission} // 6) \in \{0..3\}$):
  $$S = 10 \times 4 \times 4 = 160 \text{ states}$$
- Builds counts via vectorized `torch.bincount` over transitions $(s_t, s_{t+1})$, producing a Dirichlet-smoothed row-stochastic transition tensor $\mathbf{T} \in \mathbb{R}^{160 \times 160}$ with optional temperature scaling.
- Performs batched $h$-step state rollouts directly on CUDA/CPU tensors:
  $$\mathbf{v}^{(h)} = \mathbf{v}^{(0)} \mathbf{T}^h, \qquad h = 1, \dots, H$$
  multiplying stacked state vectors against fixed Digit ($\mathbf{M}_d \in \mathbb{R}^{160 \times 10}$), Size ($\mathbf{M}_s \in \mathbb{R}^{160 \times 2}$), and Color ($\mathbf{M}_c \in \mathbb{R}^{160 \times 3}$) projection matrices.

---

### 2.4 3-State Latent Regime Hidden Markov Model (`WinGoRegimeHMM`)

Implemented in [`analytics/regime_hmm.py`](analytics/regime_hmm.py):

- Models observed size repeat/switch transitions $o_t = \mathbb{1}[Y_t = Y_{t-1}] \in \{0, 1\}$ ($Y_t = \mathbb{1}[d_t \ge 5]$) under 3 latent regimes:
  $$\mathcal{S} = \{\text{MOMENTUM}, \text{ALTERNATION}, \text{DIFFUSION}\}$$
- Evaluates scaled Forward filtering probabilities:
  $$\tilde{\alpha}_t(j) = \left(\sum_{i=1}^3 \alpha_{t-1}(i) A_{ij}\right) B_{j, o_t}, \qquad c_t = \sum_{j=1}^3 \tilde{\alpha}_t(j), \qquad \alpha_t(j) = \frac{\tilde{\alpha}_t(j)}{c_t}$$
- Decodes the maximum-likelihood latent regime sequence via log-space Viterbi dynamic programming:
  $$\delta_t(j) = \max_{i \in \{0,1,2\}} \big[\delta_{t-1}(i) + \log A_{ij}\big] + \log B_{j, o_t}$$
- Conditions live Big/Small blending dynamically on decoded regime while dampening calls toward $0.50$ during high-entropy diffusion.

---

### 2.5 Deep GPU Architectures: Dual-Branch TCN + RoPE Transformer & Chebyshev KAN-ODE

Implemented in [`analytics/gpu_models.py`](analytics/gpu_models.py) and [`ml/kan_ode.py`](ml/kan_ode.py):

1. **Dual-Branch Causal TCN + RoPE Transformer (`_DualBranchSeqHybridNet` / `MultiTaskSequenceGPUModel`)**:
   - *Tabular Branch*: Layer-normalized SiLU MLP projection over engineered causal covariates.
   - *Causal Dilated TCN Branch*: Residual dilated 1D convolutions with causal left padding and exponential dilation factors $\delta_i = 2^i$.
   - *Rotary Positional Embedding (RoPE) Transformer*: Computes `float32` rotary frequencies $\theta_m = 10000^{-2m / d_{\text{even}}}$ (cached per dimension/length):
     $$\mathbf{q}_{\text{rot}} = \mathbf{q}\cos(t\theta) + \text{rot}(\mathbf{q})\sin(t\theta), \qquad \text{Attn}(\mathbf{Q},\mathbf{K},\mathbf{V}) = \text{softmax}\!\left(\frac{\mathbf{Q}_{\text{rot}}\mathbf{K}_{\text{rot}}^\top}{\sqrt{d_k}} + \mathbf{M}_{\text{causal}}\right)\mathbf{V}$$
   - Fuses all three embeddings to jointly predict **Big/Small (2-class)** and **Exact Digit (10-class)** heads with automatic CPU fallback on CUDA OOM.

2. **Chebyshev Kolmogorov-Arnold Network + RK4 Neural ODE (`KAN_ODE_MultiTaskModel`)**:
   - Normalizes features via $\tilde{x} = \tanh(x) \in (-1, 1)$ and evaluates recursive Chebyshev polynomials $T_0(\tilde{x}) = 1$, $T_1(\tilde{x}) = \tilde{x}$, $T_k(\tilde{x}) = 2\tilde{x}T_{k-1}(\tilde{x}) - T_{k-2}(\tilde{x})$ up to degree $D$:
     $$\mathbf{y}_{\text{KAN}, o} = \mathbf{W}_{\text{base}} \text{SiLU}(\mathbf{x}) + \sum_{i} \sum_{k=0}^{D} c_{o,i,k} T_k(\tanh(x_i))$$
   - Evolves latent state trajectories via 4th-order Runge-Kutta (`RK4`) integration across $\frac{d\mathbf{h}}{dt} = f(\mathbf{h}, t)$.

3. **Unsupervised Deep Autoencoder & Variational Autoencoder ($\beta$-VAE)**:
   - Trains under $\mathcal{L}_{\text{VAE}} = \frac{1}{B}\|\hat{\mathbf{x}} - \mathbf{x}\|_2^2 + 0.05 \cdot \left(-\frac{1}{2}\sum (1 + \log\sigma^2 - \mu^2 - \sigma^2)\right)$ with deterministic $\mathbf{z} = \mu(\mathbf{x})$ latent scoring.

---

### 2.6 Distribution-Free Split Conformal Prediction Sets

Implemented in [`ml/conformal.py`](ml/conformal.py) (`SplitConformalClassifier`):

Given out-of-sample calibration pairs $\{(X_i, Y_i)\}_{i=1}^n$ with nonconformity scores $s_i = 1 - \hat{P}(Y_i \mid X_i)$ and miscoverage level $\alpha \in (0, 1)$ (default $\alpha = 0.10 \implies 90\%$ PAC target coverage):

$$\hat{q} = \text{Quantile}_{\text{higher}}\!\left(\{s_1, \dots, s_n\},\; \min\!\left(1,\; \frac{\lceil (n+1)(1 - \alpha) \rceil}{n}\right)\right)$$

$$\mathcal{C}(X_{n+1}) = \left\{ y \in \{\text{Small}, \text{Big}\} \;:\; \hat{P}(y \mid X_{n+1}) \ge 1 - \hat{q} \right\}$$

Execution is permitted only on singleton prediction sets ($|\mathcal{C}(X_{n+1})| = 1$); empty or both-class sets ($|\mathcal{C}| \in \{0, 2\}$) trigger automated abstention.

---

### 2.7 Sniper Pareto Gate, Bankroll Circuit Breaker & Dual-Leg Hedging

- **Kelly Criterion Staking (`ml/live_predictor.py`)**: Under WinGo 30s payout $1.96\times$ (net odds $b = 0.96$) and calibrated probability $p$ ($q = 1 - p$):
  $$f^* = \max\!\left(0,\; \frac{bp - q}{b}\right), \qquad \text{Quarter-Kelly} = 0.25 f^*, \qquad \text{Half-Kelly} = 0.50 f^*$$
- **Sniper Pareto Gate & Circuit Breaker (`ml/sniper_gate.py`)**:
  - Emits `BET` only when ensemble consensus ratio $\ge 0.80$, singleton conformal set ($|\mathcal{C}| = 1$), Approximate Entropy $\le \text{ceiling}$, and confidence $\ge \text{threshold}$.
  - Automatically trips into **`STANDBY / CAPITAL_PRESERVED`** whenever executed losing rounds reach $\ge 4$ consecutive losses or rolling win rate over the last 15 executed draws drops below $45.0\%$.
- **Dual-Leg Covariance Hedging (`ml/hedging_engine.py`)**: Co-allocates primary Size leg ($1.96\times$), secondary Color protection leg (`color_hedge`, $1.96\times$ Red/Green or $4.50\times$ Violet), and tertiary Top-3 Digit triplet leg (`digit_triplet_hedge`, $9.80\times$).

---

### 2.8 Causal Feature Engineering & Purged Chronological Validation

- **Strict Causality (`ml/features.py`)**: Every tabular covariate and sliding sequence tensor `seq_windows` at target index $t$ reads strictly from draws $\le t - 1$. Streak trackers, digit omissions, rolling Shannon entropy, and FFT spectral features reset across missing-period outages (`annotate_contiguity`) and `channel_id` transitions.
- **Purged Chronological Splits (`ml/registry_models.py`, `ml/live_predictor.py`, `evaluation/holdout.py`)**: Data is partitioned sequentially as `train | purge_gap | calibration | purge_gap | evaluation` with non-overlapping chronological purge gaps.
- **Calibration & Metrics (`analytics/research_audit.py`)**: Computes Brier score, Log Loss, Expected Calibration Error (ECE), Wilson score confidence intervals, Temperature/Platt/Isotonic scaling, and effective independent ensemble size:
  $$N_{\text{eff}} = \frac{K}{1 + (K - 1)\bar{\rho}}$$

---

### 2.9 Statistical Hypothesis Testing, Cryptanalysis, Changepoints & TDA

| Domain | Module | Mathematical Methods & Tests |
|---|---|---|
| **Uniformity & Serial Randomness** | `analytics/randomness.py`, `sequences.py`, `frequency.py` | Digit Pearson $\chi^2$ ($\text{df}=9$), Binomial exact test ($p=0.5$), Wald-Wolfowitz Runs test, Lag-$k$ autocorrelation with $1.96/\sqrt{N}$ CI, Poker test, Gap test, Spectral DFT, Contiguity-aware $10\times 10$ transition $\chi^2$ + Cramér's $V$, Bitwise/XOR diagnostics |
| **Omission Survival Analysis** | `analytics/omission.py` | Contiguity-aware omission matrix & Total-Time-on-Test censoring-unbiased waiting time MLE $\frac{N - H}{H}$, Geometric($0.1$) $\chi^2$ gap goodness-of-fit |
| **Multiple Testing & FDR** | `analytics/advanced_fdr.py`, `significance.py` | Holm-Bonferroni FWER, Benjamini-Hochberg FDR, Storey positive FDR $q$-values, Monte Carlo serial-dependence permutation tests |
| **Changepoints & SPRT** | `analytics/changepoint.py`, `sprt.py` | Adams & MacKay Beta-Bernoulli BOCPD + PELT Gaussian mean-shift BIC segmentation; Wald's symmetric mixture SPRT log-likelihood ratios |
| **Nonlinear Complexity** | `analytics/complexity.py` | Contiguity-aware Lempel-Ziv (`LZ76`) with permutation null CIs, Sample Entropy (`SampEn`), Multiscale Entropy (`MSE`), Bandt-Pompe Permutation Entropy |
| **Wavelets & Spectral Entropy** | `analytics/wavelet.py`, `wavelet_spectral.py` | Dyadic Haar/Symlets-4 detail energy decomposition and Welch PSD normalized Shannon Spectral Entropy $H_{\text{spec}}$ |
| **Topological Data Analysis** | `analytics/topological.py` | Takens delay-coordinate embedding ($d=3, \tau=2$) + Vietoris-Rips Union-Find persistent homology ($\beta_0, \beta_1$, Wasserstein $L_2$ amplitude, persistent entropy) |
| **Cryptanalysis & Suffix Mining** | `analytics/prng_cipher.py`, `ppm_suffix_tree.py` | NIST Monobit/Runs/ApEn audit (vectorized ApEn), MT19937 32-bit state inversion, LCG state step model, variable-order PPM suffix tree (`max_order=5`) |
| **Distribution & Drift Monitoring** | `mlops/drift_monitor.py`, `evaluation/stability.py` | Population Stability Index ($\text{PSI}$), 2-sample KS test, ECE drift alerts, contiguous sliding-window stability scores |

---

## 3. Complete 24-Model Catalog

Defined under `MODEL_CATALOG` in [`ml/registry_models.py`](ml/registry_models.py) (`default` uses `5` live families, `pro` uses `18`, `high_performance` uses all `24`; `FAST_CORE_FAMILIES` lists `11` rapid benchmark families):

| Category | Family IDs (`MODEL_CATALOG`) | Hardware & Modeling Notes |
|---|---|---|
| **Markov Core (1)** | `markov_multi_param` | Adaptive multi-order sequence tables + L2 regularized tabular head |
| **Classical & Boosters (9)** | `logistic_regression`, `random_forest`, `extra_trees`, `svm`, `knn`, `decision_tree`, `gradient_boosting`, `hist_gradient_boosting`, `lightgbm` | CPU tabular ensembles (`ml/classical.py`; `lightgbm` uses `device_type='cpu'`) |
| **GPU Gradient Boosters (2)** | `xgboost`, `catboost` | CUDA `tree_method="hist"` / GPU task with automatic CPU fallback |
| **Unsupervised Anomaly (4)** | `isolation_forest`, `one_class_svm`, `deep_autoencoder`, `deep_vae` | Heuristic anomaly-probability adapters & PyTorch AE / $\beta$-VAE |
| **PyTorch Sequence & Deep Neural Nets (8)** | `deep_resnet`, `deep_tcn`, `deep_transformer`, `deep_bilstm_attn`, `deep_mlp_mixer`, `deep_multitask_digit`, `deep_tfgated`, `deep_kan` | Mixed-precision CUDA AMP (`float16`/`bfloat16` + OOM CPU fallback); includes Dual-Branch TCN+RoPE MultiTask BS+10D, Temporal Fusion Gated Net, and Chebyshev KAN-ODE |

*(Plus `TensorMarkov5D` and `WinGoRegimeHMM` operating alongside `LivePredictionEngine` in [`ml/live_predictor.py`](ml/live_predictor.py).)*

---

## 4. Repository Structure

```text
wingo_analytics/
├── app.py                      # Main Streamlit application entrypoint
├── run_poller.py               # Background YaarWin HTTP/WS ingestion worker
├── run_ml_analysis.py          # Standalone CLI research & deep ML evaluation runner
├── pyproject.toml              # Package metadata, Ruff & Pytest configuration
├── requirements.txt            # Runtime & ML/DL dependencies
├── requirements-dev.txt        # Test, property-fuzzing & lint dependencies (pytest, hypothesis, ruff)
├── Dockerfile                  # Container image definition
├── docker-compose.yml          # API + Poller + Dashboard compose stack (`entrypoint: []`)
├── docker-compose.prod.yml     # GPU resource & healthcheck compose overlay
├── core/                       # Canonical ingest, rollover ordering, validation, masking, logging (with Rust fallbacks)
├── database/                   # DuckDB connection pool, IPC locking, schema migration, Parquet repo
├── ingestion/                  # Failover source manager, SQLite WAL queue, WebSocket client
├── time_service/               # Synchronized UTC/IST clock, drift estimation & window filtering
├── analytics/                  # Statistical tests, CUDA models, BOCPD, HMM, TDA, wavelets, PRNG, FDR
├── ml/                         # Causal features, 24-model catalog, Markov, Conformal, KAN-ODE, Scorecard
├── mlops/                      # Model registry, Champion/Challenger, Ledger, Optuna HPO, Drift, Shadow
├── compute/                    # Priority GPU job scheduler, CUDA Graphs, shared-memory ring buffer
├── evaluation/                 # Holdout splits, sliding stability & diagnostic compiler
├── exports/                    # CSV, JSON, LaTeX & Markdown/HTML report generators
├── services/                   # Data fetcher, live trainer, paper trader, system monitor, CUDA/GBDT sidecar (`ml_sidecar.py`), Telegram, edge sync
├── operations/                 # Process supervisor, watchdog, RBAC auth, parameters store, DR backups
├── api/                        # FastAPI server exposing health, Prometheus metrics & 44 app routes
├── dashboard/                  # Modular Streamlit UI views + WebAudio custom components
├── wingo-rs/                   # 6-crate Rust workspace (`wingo-core`, `wingo-math`, `wingo-store`, `wingo-ingest`, `wingo-server`, `wingo-py` PyO3 bridge)
├── cloudflare/wingo-web/       # Cloudflare Workers gateway, KV public summary & React SPA
├── scripts/                    # System health diagnostic (`health_check.py`), TLS cert generator & edge smoke test
└── tests/                      # 60 Python pytest modules (`tests/conftest.py` isolates DB/state per test)
```

---

## 5. Quick Start & Operations

### Prerequisites
- **Python 3.12+**
- Optional **Rust stable toolchain + DuckDB v2.0.1 C-API** for building `wingo-rs/` (`wingo-server`, `wingo-supervisor`, `wingo-health`, and PyO3 `wingo_rs`).
- Optional **NVIDIA CUDA GPU** (falls back to CPU cleanly when CUDA is unavailable).
- Optional **Node.js 22+** for the Cloudflare Worker gateway in `cloudflare/wingo-web/`.

### Installation

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements-dev.txt
cp .env.example .env
```

Edit `.env` to configure optional credentials (`WINGO_API_KEY`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, or `WINGO_DB_PATH`).

### Launching the Platform

- **Windows Launchers**: `WinGo_Command_Center.bat`, `start_production.bat`, or `start_platform.bat` (`stop_platform.bat` to halt cleanly)
- **Cross-Platform Supervised Stack**:
  ```bash
  python operations/supervisor.py --start
  python operations/supervisor.py --status
  python operations/supervisor.py --stop
  ```
- **Platform Health Check**:
  ```bash
  python scripts/health_check.py
  ```
- **Standalone Offline ML Evaluation CLI**:
  ```bash
  python run_ml_analysis.py --source db --tier fast --out exports/ml_reports
  ```
- **Docker Compose**:
  ```bash
  docker compose up --build
  ```

---

## 6. REST API, Edge Gateway & Live Workspaces

Full OpenAPI documentation is served locally at `http://127.0.0.1:8000/docs` when public hardening is disabled (see [API_REFERENCE.md](API_REFERENCE.md) for all `44` app routes and [cloudflare/SECURITY_RUNBOOK.md](cloudflare/SECURITY_RUNBOOK.md) for remote edge deployment).

- **Public Probes**: `GET /health`, `GET /health/live`, `GET /health/ready`, `GET /metrics`.
- **Live Telemetry & Projection**: `GET /api/v1/feed`, `GET /api/v1/sources`, `GET /api/v1/time`, `GET /api/v1/forecast/live`, `GET /api/v1/public/projection`, `GET /api/v1/records`.
- **Training & GPU Control**: `GET /api/v1/training/live/status`, `POST /api/v1/training/live/start|stop|trigger`, `GET /api/v1/gpu/status`, `POST /api/v1/models/benchmark`.
- **Governance, Telegram & DR**: `GET/POST /api/v1/parameters`, `GET/POST /api/v1/telegram/*`, `GET/POST /api/v1/backups/*`, `GET /api/v1/watchdog`, `POST /api/v1/system/stop-all`, `POST /api/v1/system/kill`.

Streamlit UI workspaces (`http://127.0.0.1:8501`):
- `?view=cockpit` — Live draw countdown, multi-horizon Next-1..Next-5 probabilities, Regime HMM status, Sniper Pareto Gate, and Kelly allocation.
- `?view=bead_road` — Live-synced Bead Road grid and Out-of-Sample Empirical Scorecard Ledger.
- `?view=calibration` — Reliability calibration diagnostics & Conformal coverage telemetry.
- `?view=gpu_radar` — CUDA/NVML VRAM utilization and model consensus radar.
- `?view=strategy` — Dual-leg hedge breakdown and autonomous paper trading ledger.

---

## 7. Verification, Testing & Linting

```bash
ruff check .
pytest tests --tb=short -q
cd wingo-rs && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace
```

Latest verified checks on `main`:
- **`ruff check .`**: `All checks passed!` (`0` errors).
- **`pytest tests --tb=short -q`**: `309 passed` (`0` failed, `0` skipped, `0` warnings; includes `tests/test_rust_parity.py` PyO3 parity & Hypothesis tests).
- **`wingo-rs` (`cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace`)**: `0` warnings, `24 passed; 0 failed` (`wingo-core`: 4, `wingo-math`: 8, `wingo-store`: 3, `wingo-ingest`: 5, `wingo-server`: 4).
- **`cloudflare/wingo-web` (`npm run typecheck && npm run test && npm run build`)**: `0` TypeScript errors across `16` files, `12 passed` Vitest specs, and SHA-384 SRI verified bundle build.

---

## 8. License

Licensed under the [MIT License](LICENSE). See also [SECURITY_AND_GOVERNANCE.md](SECURITY_AND_GOVERNANCE.md) and [PRODUCTION_RUNBOOK.md](PRODUCTION_RUNBOOK.md).
