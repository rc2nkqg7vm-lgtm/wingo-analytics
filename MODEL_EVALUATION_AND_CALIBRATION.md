# Model Evaluation, Calibration & MLOps Governance

## Evaluation, Drift, Champion/Challenger & Shadow Modules
- `mlops/evaluation_ledger.py` — `EvaluationLedger` (`record_benchmark_results`, `list_evaluations`). Wired into both FastAPI `/api/v1/models/benchmark` and CLI `run_ml_analysis.py`.
- `mlops/registry.py` — `ModelRegistry` (model versions, code/dataset hashes, single active champion enforcement, promotion, rollback).
- `mlops/champion_challenger.py` — `ChampionChallengerManager` (`evaluate_challenger`, `promote_if_eligible`, `rollback`; enforces minimum eval sample size, ECE ceiling, and Brier improvement margin gates).
- `mlops/drift_monitor.py` — `DriftMonitor`, `compute_psi` (Population Stability Index & KS drift checks).
- `mlops/shadow_mode.py` — `ShadowEvaluator` (side-by-side non-intrusive shadow scoring).
- `mlops/experiments.py` — `ExperimentManager` (Optuna/Grid/Random HPO trials).
- `ml/conformal.py` — `SplitConformalClassifier` (distribution-free finite-sample prediction sets).
- `evaluation/holdout.py` — `chronological_split`, `compare_digit_distributions`, `compare_big_small_rates`, `run_holdout_evaluation`.
- `evaluation/stability.py` — `sliding_chi_square`, `sliding_big_small_balance`, `overall_stability_score`.
- `evaluation/diagnostics.py` — `compile_diagnostic_report`, `_interpret_p`, `sensitivity_summary`.

## Calibration & Chronological Holdout Design
- **Chronological Splitting (`ml/registry_models.py`, `ml/live_predictor.py`, `evaluation/holdout.py`):** Partitions sequences into `train | purge_gap | calibration | purge_gap | evaluation` so out-of-sample metrics and ensemble weights never leak calibration or test labels.
- **Probabilistic Metrics:** Accuracy, Precision, Recall, F1, Brier Score, Log Loss, Expected Calibration Error (ECE), Wilson confidence intervals, and effective independent ensemble size `N_eff`.
- **Null Reference Reporting:** Every evaluation records comparison against coin-flip (`0.50` Big/Small) and uniform (`0.10` digit) baselines.
