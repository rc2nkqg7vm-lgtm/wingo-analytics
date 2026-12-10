# Forensic Audit & Engineering Remediation Report

Tracks verified defects resolved across the V1→V3 restoration and subsequent engineering audit & refactoring pass.

| Defect / Gap | Remediation Implemented | Verification Evidence |
|---|---|---|
| F-26 17-digit midnight rollover | Canonical 17-digit `period` ordering & channel scoping | `tests/test_stage4_repairs.py` |
| Timezone mismatch (IST vs UTC) | `time_service/clock.py` converts `Asia/Kolkata` -> `UTC`; `_to_utc_ts` handles ISO & epoch; `format="mixed"` support | `tests/test_stage5_6_ingestion.py`, `tests/test_stage10_ops_api.py`, `tests/test_phase2_db_ops_services.py` |
| TLS `verify=False` risk | Enforced `verify=True` with static AST verification across Python modules | `tests/test_stage14_security_properties.py` |
| DL input shape, `predict_proba` & OOM gaps | `_TorchBaseClassifier.fit` uses `X_arr.shape[-1]`; CUDA OOM fallback on sequence hybrids; RoPE buffer caching | `tests/test_stage7_9_ml_mlops.py`, `tests/test_phase3_ml_analytics.py` |
| XGBoost / LightGBM / SVM calibration | `XGBoostCUDAWrapper` CPU inference safety; LightGBM `CPU_ONLY` honest reporting; calibrated SVM (`len(X_cal) >= 12`) | `tests/test_stage7_9_ml_mlops.py`, `tests/test_phase3_ml_analytics.py` |
| Live ensemble lookahead & seeded fallback | Added chronological `purge_gap=5` in `fit_all()`, holdout-evaluated weights, deterministic Markov fallback | `tests/test_phase3_ml_analytics.py` |
| Overconfident / correlated voting | Added `N_eff` independence correction, Brier/LogLoss/ECE calibration, chronological holdouts | `analytics/research_audit.py`, `run_ml_analysis.py` |
| CSV/HTML/LaTeX escaping & XLSX zip bounds | Unified OWASP formula escaping (`exports/csv_export.py`), HTML `<h2>` fix (`narrative_report.py`), `NaN`/`None` LaTeX formatting, XLSX zip-bomb guard | `tests/test_stage14_security_properties.py`, `tests/test_phase1_security_integrity.py` |
| Tunnel IP / Auth bypass & SSRF | Fixed `127.0.0.1` admin bypass behind `cloudflared`, enforced `CF-Connecting-IP` proxy gating, SSRF URL checks (`operations/parameters.py`) | `tests/test_edge_security_and_projection.py`, `tests/test_phase1_security_integrity.py` |
| Runtime DB isolation & DR corruption recovery | Honored `WINGO_DB_PATH` everywhere, serialized RO→RW DuckDB fallbacks, handled legacy v1 migrations without `big_small`, added corrupt-DB salvage before restore | `tests/test_runtime_isolation.py`, `tests/test_phase4_coverage_gaps.py` |
