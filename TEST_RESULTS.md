# Test Suite & Static Analysis Verification

## Test Inventory (29 test modules)
- `tests/test_advanced_fdr.py`
- `tests/test_changepoint.py`
- `tests/test_complexity.py`
- `tests/test_core.py`
- `tests/test_database.py`
- `tests/test_evaluation.py`
- `tests/test_explanation.py`
- `tests/test_exports.py`
- `tests/test_frequency.py`
- `tests/test_ingestion.py`
- `tests/test_latex_export.py`
- `tests/test_markov_order.py`
- `tests/test_omission.py`
- `tests/test_probability.py`
- `tests/test_randomness_nist.py`
- `tests/test_sequences.py`
- `tests/test_significance.py`
- `tests/test_sprt.py`
- `tests/test_stage10_ops_api.py`
- `tests/test_stage11_ui_controls.py`
- `tests/test_stage12_performance.py`
- `tests/test_stage14_security_properties.py`
- `tests/test_stage4_repairs.py`
- `tests/test_stage5_6_ingestion.py`
- `tests/test_stage7_9_ml_mlops.py`
- `tests/test_temporal.py`
- `tests/test_ui.py`
- `tests/test_validation.py`
- `tests/test_wavelet.py`

## Verification Gates
- **Linter (`ruff check`):** Across core modules, dashboard views, CLI runners, and Stage 4–14 test modules -> `All checks passed!` (exit `0`).
- **Full Pytest Suite (`pytest tests -q --tb=short -s`):** `170 passed, 1 warning in 49.82s` (exit `0`; single warning is third-party `fastapi/testclient.py:1: StarletteDeprecationWarning`).
- **Property-Based & Security Tests (`tests/test_stage14_security_properties.py`):** Uses `hypothesis==6.170.15` for invariant fuzzing, AST `verify=True` TLS scans, and CSV formula sanitization tests.
- **Live DB Safety:** All test runs use temporary isolated DuckDB databases so live `data/database/wingo.duckdb` rows stay unmodified.
