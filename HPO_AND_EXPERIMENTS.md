# Hyperparameter Optimization (HPO) & Experiment Tracking

## Experiment & Registry Modules
- `mlops/experiments.py` — `ExperimentManager` (`run_hpo_study`, `_persist_trial`, `list_experiments`).
- `mlops/registry.py` — `ModelRegistry` (`register_model`, `get_model`, `list_models`, `promote_to_champion`, `rollback_to_model`, `get_champion`, `compute_code_hash`). Setting `is_champion=True` in `register_model` demotes prior champions for the same channel/target invariant cleanly.
- `mlops/__init__.py` — Package exports across experiment tracking, registry, ledger, drift, shadow, and champion/challenger modules.

## Supported HPO Strategies (`optuna==5.0.0`)
- **Bayesian / TPE (`optuna`)**: Adaptive search minimizing chronological validation Brier score / log loss.
- **Grid & Random Search**: Deterministic bounded sweeps for reproducible comparisons.
- **Experiment Provenance:** Trials store hyperparameter payloads, dataset hashes, runtime duration, executed device, and holdout scores in DuckDB tables `experiments` and `evaluation_ledger`.
