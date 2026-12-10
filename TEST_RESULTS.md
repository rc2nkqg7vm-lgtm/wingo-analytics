# Test Suite & Static Analysis Verification

## Python Test Inventory (`59` modules)
- `tests/test_accuracy_circuit_breaker.py`
- `tests/test_accuracy_ux_breakthroughs.py`
- `tests/test_advanced_fdr.py`
- `tests/test_all_engines_integration.py`
- `tests/test_changepoint.py`
- `tests/test_code_review_regressions.py`
- `tests/test_complexity.py`
- `tests/test_conformal.py`
- `tests/test_core.py`
- `tests/test_cuda_graphs_shm.py`
- `tests/test_database.py`
- `tests/test_deep_ensemble_3m.py`
- `tests/test_edge_security_and_projection.py`
- `tests/test_enterprise_grade.py`
- `tests/test_evaluation.py`
- `tests/test_explanation.py`
- `tests/test_exports.py`
- `tests/test_frequency.py`
- `tests/test_ingestion.py`
- `tests/test_kan_ode.py`
- `tests/test_latex_export.py`
- `tests/test_live_forecast_refresh.py`
- `tests/test_markov_order.py`
- `tests/test_modular_live_home.py`
- `tests/test_omission.py`
- `tests/test_phase1_security_integrity.py`
- `tests/test_phase2_db_ops_services.py`
- `tests/test_phase3_ml_analytics.py`
- `tests/test_phase4_coverage_gaps.py`
- `tests/test_prng_cipher.py`
- `tests/test_probability.py`
- `tests/test_quality_hardening.py`
- `tests/test_randomness_nist.py`
- `tests/test_regime_hmm.py`
- `tests/test_runtime_isolation.py`
- `tests/test_sequences.py`
- `tests/test_significance.py`
- `tests/test_sprt.py`
- `tests/test_stage10_ops_api.py`
- `tests/test_stage11_ui_controls.py`
- `tests/test_stage12_performance.py`
- `tests/test_stage14_security_properties.py`
- `tests/test_stage15_live_forecast_ist.py`
- `tests/test_stage16_production.py`
- `tests/test_stage4_repairs.py`
- `tests/test_stage5_6_ingestion.py`
- `tests/test_stage7_9_ml_mlops.py`
- `tests/test_streak_prediction_integrity.py`
- `tests/test_telegram_bot.py`
- `tests/test_temporal.py`
- `tests/test_tensor_markov_fix.py`
- `tests/test_topological.py`
- `tests/test_ui.py`
- `tests/test_ux_laws.py`
- `tests/test_validation.py`
- `tests/test_wavelet.py`
- `tests/test_wavelet_spectral.py`
- `tests/test_zero_buffering_latency.py`
- `tests/test_zero_lag_live_dispatch.py`

Pytest markers in `pyproject.toml`: `slow`, `ui`, `benchmark`.

## Edge Worker Test Inventory (`1` module)
- `cloudflare/wingo-web/test/index.test.ts`

## Latest Verified Runs
- **Ruff (`ruff check .`):** `All checks passed!` (exit `0`).
- **Full Python Suite (`pytest tests --tb=short -q`):** `304 passed, 37 warnings in 202.26s` (`0` failed, `0` skipped; warnings from third-party `fastapi.testclient`, pandas `concat` `NaT`, and scikit-learn `LogisticRegression(..., n_jobs=4)` deprecations).
- **Cloudflare Edge Typecheck (`npm run typecheck`):** `0` errors across `16` files.
- **Cloudflare Edge Tests (`npm run test`):** `12 passed` (`0` failed).
- **Cloudflare Edge Build (`npm run build`):** Built cleanly with `integrity="sha384-..."` script and stylesheet hashes in `index.html`.
- **Live DB Isolation:** `tests/conftest.py` redirects `WINGO_DB_PATH`, logs, checkpoints, scorecard, and singletons into `tmp_path` on every test so live `data/database/wingo.duckdb` files stay untouched.
