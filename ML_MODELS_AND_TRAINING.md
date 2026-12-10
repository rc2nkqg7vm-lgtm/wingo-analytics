# ML/DL Model Catalog (24 Families) & Continuous GPU Training Pipeline

## Model, Feature & Live Forecasting Modules
- `ml/features.py` — Strictly causal `.shift(1)` feature matrix + contiguous sequence windows (`DEFAULT_SEQ_LEN=24`), masking rolling entropy and FFT spectral windows across contiguity breaks.
- `ml/classical.py` — `ClassicalEstimatorWrapper` (`_fit_catboost`, `_fit_lightgbm`, `build_classical_model`, `CalibratedClassifierCV` for SVM).
- `ml/anomaly.py` — `UnsupervisedAnomalyWrapper` (`build_anomaly_model`, heuristic anomaly-to-probability adapters for `isolation_forest` and `one_class_svm`).
- `ml/deep_models.py` — `DeepModelWrapper` & `build_deep_model` wrapping 10 PyTorch architectures (`deep_resnet`, `deep_tcn`, `deep_transformer`, `deep_bilstm_attn`, `deep_mlp_mixer`, `deep_multitask_digit`, `deep_tfgated`, `deep_kan`, `deep_autoencoder`, `deep_vae`).
- `ml/kan_ode.py` — `KAN_ODE_MultiTaskModel` (Chebyshev polynomial KAN + RK4 Neural ODE).
- `ml/markov_model.py` — `MultiParamMarkovModel` (variable orders `1..7`, Dirichlet `alpha`, recency `decay_halflife`, `temperature`, Chapman-Kolmogorov `+1..+5` horizon propagation).
- `ml/live_predictor.py` — `LivePredictionEngine` (`fit_all` with `purge_gap=5`, `fit_fast_preview`, `predict_multi_horizon`) & `compute_gpu_live_report` vectorized statistical report, alongside `TensorMarkov5D` and `WinGoRegimeHMM`.
- `services/live_trainer.py` — `ContinuousLiveTrainer` background training worker & HMAC edge projection sync.
- `ml/registry_models.py` — `MODEL_CATALOG` (`24` families), `FAST_CORE_FAMILIES` (`11` families), `list_model_families`, `build_model_by_family`, `compute_permutation_drivers`, `run_unified_model_benchmark`.

## Complete `MODEL_CATALOG` (24 Registered Model Families)
`FAST_CORE_FAMILIES` (`11` families): `markov_multi_param`, `logistic_regression`, `random_forest`, `extra_trees`, `hist_gradient_boosting`, `xgboost`, `lightgbm`, `catboost`, `deep_resnet`, `deep_tcn`, `deep_bilstm_attn`.

| Model ID | Display Name | Category | GPU | Sequence | Unsupervised |
|---|---|---|---|---|---|
| `logistic_regression` | `Logistic Regression` | `classical` | `False` | `False` | `False` |
| `random_forest` | `Random Forest` | `classical` | `False` | `False` | `False` |
| `extra_trees` | `Extra Trees` | `classical` | `False` | `False` | `False` |
| `svm` | `SVM` | `classical` | `False` | `False` | `False` |
| `knn` | `KNN` | `classical` | `False` | `False` | `False` |
| `decision_tree` | `Decision Tree` | `classical` | `False` | `False` | `False` |
| `gradient_boosting` | `Gradient Boosting` | `classical` | `False` | `False` | `False` |
| `hist_gradient_boosting` | `HistGradientBoosting` | `classical` | `False` | `False` | `False` |
| `xgboost` | `XGBoost` | `gpu_tree` | `True` | `False` | `False` |
| `lightgbm` | `LightGBM` | `classical` | `False` | `False` | `False` |
| `catboost` | `CatBoost` | `gpu_tree` | `True` | `False` | `False` |
| `isolation_forest` | `Isolation Forest` | `anomaly` | `False` | `False` | `True` |
| `one_class_svm` | `One-Class SVM` | `anomaly` | `False` | `False` | `True` |
| `deep_resnet` | `Deep ResNet (PyTorch)` | `deep_cuda` | `True` | `False` | `False` |
| `deep_tcn` | `TCN Sequence Net` | `deep_cuda` | `True` | `True` | `False` |
| `deep_transformer` | `RoPE Transformer` | `deep_cuda` | `True` | `True` | `False` |
| `deep_bilstm_attn` | `BiLSTM Attention (PyTorch)` | `deep_cuda` | `True` | `True` | `False` |
| `deep_mlp_mixer` | `MLP-Mixer TabNet (PyTorch)` | `deep_cuda` | `True` | `False` | `False` |
| `deep_multitask_digit` | `Multi-Task Hybrid (BS+10D)` | `deep_cuda` | `True` | `True` | `False` |
| `deep_tfgated` | `Temporal Fusion Gated (PyTorch)` | `deep_cuda` | `True` | `True` | `False` |
| `deep_kan` | `Chebyshev KAN-ODE (PyTorch)` | `deep_cuda` | `True` | `True` | `False` |
| `deep_autoencoder` | `Autoencoder` | `deep_cuda` | `True` | `False` | `True` |
| `deep_vae` | `VAE` | `deep_cuda` | `True` | `False` | `True` |
| `markov_multi_param` | `Multi-Param Markov Chain` | `markov` | `False` | `True` | `False` |

## Causal & Modeling Guardrails
- `LivePredictionEngine` scale tiers train `5` families in `default`, `18` in `pro`, and all `24` `MODEL_CATALOG` families in `high_performance` using a purged chronological holdout (`purge_gap=5`) for Brier-weighted ensemble consensus.
- Unsupervised anomaly models (`isolation_forest`, `one_class_svm`, `deep_autoencoder`, `deep_vae`) do not fit direct class boundaries; they output heuristic anomaly-derived score transformations for monitoring and experimental comparison.
- `_TorchBaseClassifier.fit` sizes input dimensions dynamically from `X_arr.shape[-1]`, and CUDA sequence models automatically fall back to host CPU execution on CUDA OOM errors.
- LightGBM executes on CPU (`lightgbm_gpu_available=False`); CatBoost, XGBoost (`XGBoostCUDAWrapper`), and the 10 PyTorch families execute on CUDA when available with CPU fallback.
