# Forensic Audit Remediation Report (V1 + V2 -> V3 Unified)

Maps critical audit findings from `forensic_audit_report.md` and `RESTORATION_MATRIX.md` to verified code fixes and tests.

| Defect / Gap | Remediation Implemented | Verification Evidence |
|---|---|---|
| F-26 17-digit midnight rollover | Canonical 17-digit `period` ordering & channel scoping | `tests/test_stage4_repairs.py` |
| Timezone mismatch (IST vs UTC) | `time_service/clock.py` converts `Asia/Kolkata` -> `UTC`; `_to_utc_ts` handles ISO & epoch | `tests/test_stage5_6_ingestion.py`, `tests/test_stage10_ops_api.py` |
| TLS `verify=False` risk | Forbidden; static AST check enforces `verify=True` across Python modules | `tests/test_stage14_security_properties.py` |
| DL input shape & `predict_proba` gaps | `_TorchBaseClassifier.fit` uses `X_arr.shape[-1]`; `TCN`/`Transformer` `predict_proba` + `MultiTaskDigitAdapter` fix | `tests/test_stage7_9_ml_mlops.py` |
| XGBoost CUDA/CPU device mismatch | `XGBoostCUDAWrapper` fits on CUDA and predicts safely on CPU | `tests/test_stage7_9_ml_mlops.py` |
| Uncalibrated SVM & small splits | `ml/classical.py` adds `CalibratedClassifierCV`; `ml/registry_models.py` enforces `len(X_cal) >= 12` | `tests/test_stage7_9_ml_mlops.py` |
| LightGBM GPU build mismatch | Configured explicitly as `CPU_ONLY` (`device_type='cpu'`) | `ml/classical.py`, `ml/registry_models.py` |
| Overconfident / correlated voting | Added `N_eff` independence correction, Brier/LogLoss/ECE calibration, chronological holdouts | `analytics/research_audit.py`, `run_ml_analysis.py` |
| CSV formula injection | `_sanitize_csv_cell` escapes formula prefixes before CSV serialization | `exports/csv_export.py`, `tests/test_stage14_security_properties.py` |
