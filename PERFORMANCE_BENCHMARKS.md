# Performance Benchmarks (`tests/test_stage12_performance.py`)

Measured on host workstation (`NVIDIA GeForce RTX 3050 Laptop GPU`, `4096.0` MiB VRAM, CUDA `12.6`, Python 3.12 `.venv`, `duckdb==1.5.6`).

## Latency Measurements (Stage 12 Verification Run)

| Benchmark | Sample Size | Observed Latency |
|---|---|---|
| Data normalization | 100 rows | `p50=18.72ms`, `p95=20.66ms` |
| DuckDB single-row persist | 1 row | `p50=85.96ms`, `p95=92.77ms` |
| Statistical suite execution | 500 rows | `p50=53.91ms`, `p95=54.66ms` |
| Probability & entropy report | 500 rows | `228.98ms` |
| FastAPI endpoint GET round-trip | TestClient | `p50=53.16ms`, `p95=69.26ms` |

*(Re-verified on the final post-edit pytest run recorded in `TEST_RESULTS.md`.)*
