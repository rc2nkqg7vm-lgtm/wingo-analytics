# ADR-001: Canonical Control Plane & DuckDB Version Alignment

- **Status:** Accepted (2026-12-22)
- **Context:** `wingo-analytics` accumulated two overlapping HTTP control planes (`api/server.py` FastAPI and `wingo-rs/crates/wingo-server` Axum) plus DuckDB ABI skew (`duckdb==1.5.6` in Python vs `libduckdb-sys 1.20001.0` / `v2.0.1` in Rust).
- **Decision:**
  1. **FastAPI (`api/server.py`) + `wingo_rs` PyO3 bridge** is the **single canonical control plane** for live ingestion, continuous RTX CUDA training, Telegram broadcasts, and Cloudflare Edge publishing.
  2. **`wingo-rs/crates/wingo-server`** remains an optional standalone Rust API / fallback binary (clearly reporting `degraded: true` and `applied: false` for Python-only ML/live sidecar operations rather than silently stubbing them).
  3. **DuckDB `2.0.1`** is the canonical shared database version across Python and Rust (`wingo-rs`), eliminating cross-runtime storage/WAL format skew.
  4. **Live Scorecard Purity:** Synthetic 3-rule historical backfills are quarantined behind `include_synthetic_backfill=True` so UI, Telegram, and Cloudflare KV publish **only** real issued predictions.
- **Consequences:**
  - Zero duplicate feature chase between Axum and FastAPI.
  - Shared `data/database/wingo.duckdb` files open cleanly in both runtimes.
  - Future Rust expansion should prioritize PyO3 math/temporal bindings and async offloading before duplicating orchestration routes.
