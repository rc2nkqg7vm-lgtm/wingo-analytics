# Hyperparameter Optimization (HPO) & Experiment Tracking

## Experiment & Registry Modules
### `mlops/experiments.py` (185 lines)
- Class `ExperimentManager` (L40): `__init__`, `run_hpo_study`, `_persist_trial`, `list_experiments`
### `mlops/registry.py` (172 lines)
- Class `ModelRegistry` (L28): `__init__`, `register_model`, `get_model`, `list_models`, `promote_to_champion`, `rollback_to_model`, `get_champion`
- Top-level functions: `compute_code_hash` (L15)
### `mlops/__init__.py` (22 lines)

## Supported HPO Strategies (`optuna==5.0.0`)
- **Bayesian / TPE (`optuna`)**: Adaptive search minimizing chronological validation Brier score / log loss.
- **Grid & Random Search**: Deterministic bounded sweeps for reproducible comparisons.
- **Experiment Provenance:** Trials store hyperparameter payloads, dataset hashes, runtime duration, and holdout scores in DuckDB tables `experiments` and `evaluation_ledger`.
