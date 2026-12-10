# Performance Benchmarks (`tests/test_stage12_performance.py`)

Measured on Windows 11 host (`Python 3.12.16`, `duckdb==1.5.6`, `pytest tests/test_stage12_performance.py -s`).

## Latency Measurements (Observed Run)

| Benchmark | Sample Size | Observed Latency |
|---|---|---|
| Data normalization | 100 rows | `p50=31.31ms`, `p95=40.04ms` |
| DuckDB single-row persist | 1 row | `p50=121.09ms`, `p95=148.83ms` |
| Statistical suite execution | 500 rows | `p50=63.55ms`, `p95=72.04ms` |
| Probability & entropy report | 500 rows | `253.69ms` |
| FastAPI endpoint GET round-trip | TestClient | `p50=69.85ms`, `p95=177.66ms` |

Reproducible benchmark command: `pytest tests/test_stage12_performance.py -s` (slow/wall-clock timing budgets tagged with `@pytest.mark.benchmark`).
