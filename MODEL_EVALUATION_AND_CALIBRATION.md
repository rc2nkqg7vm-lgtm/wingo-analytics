# Model Evaluation, Calibration & MLOps Governance

## Evaluation, Drift, Champion/Challenger & Shadow Modules
### `mlops/evaluation_ledger.py` (108 lines)
- Class `EvaluationLedger` (L15): `__init__`, `record_benchmark_results`, `list_evaluations`
### `mlops/registry.py` (172 lines)
- Class `ModelRegistry` (L28): `__init__`, `register_model`, `get_model`, `list_models`, `promote_to_champion`, `rollback_to_model`, `get_champion`
- Top-level functions: `compute_code_hash` (L15)
### `mlops/champion_challenger.py` (83 lines)
- Class `ChampionChallengerManager` (L10): `__init__`, `evaluate_challenger`, `promote_if_eligible`, `rollback`
### `mlops/drift_monitor.py` (116 lines)
- Class `DriftMonitor` (L39): `__init__`, `assess_dataframe_drift`, `get_history`
- Top-level functions: `compute_psi` (L17)
### `mlops/shadow_mode.py` (54 lines)
- Class `ShadowEvaluator` (L15): `evaluate_shadow_pair`
### `mlops/experiments.py` (185 lines)
- Class `ExperimentManager` (L40): `__init__`, `run_hpo_study`, `_persist_trial`, `list_experiments`
### `evaluation/holdout.py` (215 lines)
- Top-level functions: `chronological_split` (L17), `compare_digit_distributions` (L54), `compare_big_small_rates` (L128), `run_holdout_evaluation` (L177)
### `evaluation/stability.py` (157 lines)
- Top-level functions: `sliding_chi_square` (L19), `sliding_big_small_balance` (L63), `overall_stability_score` (L103)
### `evaluation/diagnostics.py` (182 lines)
- Top-level functions: `compile_diagnostic_report` (L13), `_interpret_p` (L128), `sensitivity_summary` (L147)

## Calibration & Chronological Holdout Design
- **Chronological Splitting (`ml/registry_models.py`, `evaluation/holdout.py`):** Partitions into `train`, `calibration` (`len(X_cal) >= 12`), and out-of-sample `holdout` folds with purge gaps so zero future leakage occurs.
- **Probabilistic Metrics:** Accuracy, Precision, Recall, F1, Brier Score, Log Loss, Expected Calibration Error (ECE), and `N_eff` independence adjustment (`run_ml_analysis.py` baseline verification with `synthetic_rng(n=300)` measured `N_eff: 2.491 / 9`, Best Calibrated Brier Model: `CatBoost` `0.2311`).
- **Lifecycle Governance (`mlops/champion_challenger.py`, `mlops/shadow_mode.py`, `mlops/drift_monitor.py`):** Manages candidate -> challenger -> champion promotions, instant rollback, passive shadow evaluation, and PSI/KS/ECE drift telemetry.
