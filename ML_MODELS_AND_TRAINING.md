# ML/DL Model Catalog (22 Families) & Continuous GPU Training Pipeline

## Model, Feature & Live Forecasting Modules
- `ml/features.py` — Strictly causal `.shift(1)` feature matrix + contiguous sequence windows (`DEFAULT_SEQ_LEN=24`).
- `ml/classical.py` — `ClassicalEstimatorWrapper` (`_fit_catboost`, `_fit_lightgbm`, `build_classical_model`, `CalibratedClassifierCV` for SVM).
- `ml/anomaly.py` — `UnsupervisedAnomalyWrapper` (`build_anomaly_model`).
- `ml/deep_models.py` — `DeepModelWrapper` & `build_deep_model` (8 PyTorch CUDA architectures: ResNet, TCN, RoPE Transformer, BiLSTM+Attention, MLP-Mixer, MultiTask BS+10D, Autoencoder, VAE).
- `ml/markov_model.py` — `MultiParamMarkovModel` (variable orders `1..7`, Dirichlet `alpha`, recency `decay_halflife`, `temperature`, Chapman-Kolmogorov `+1..+5` horizon propagation).
- `ml/live_predictor.py` — `LivePredictionEngine` & CUDA vectorized `compute_gpu_live_report` (Next-1 & Next-5 calibrated predictions in IST with statistical Probability Reference).
- `services/live_trainer.py` — `ContinuousLiveTrainer` background simultaneous GPU learning worker & atomic JSON snapshot publisher.
- `ml/registry_models.py` — `MODEL_CATALOG` (`22` families), `list_model_families`, `build_model_by_family`, `compute_permutation_drivers`, `run_unified_model_benchmark`.

## Complete `MODEL_CATALOG` (22 Registered Model Families)
`FAST_CORE_FAMILIES`: `markov_multi_param`, `logistic_regression`, `random_forest`, `extra_trees`, `hist_gradient_boosting`, `xgboost`, `lightgbm`, `catboost`, `deep_resnet`, `deep_tcn`, `deep_bilstm_attn`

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
| `deep_autoencoder` | `Autoencoder` | `deep_cuda` | `True` | `False` | `True` |
| `deep_vae` | `VAE` | `deep_cuda` | `True` | `False` | `True` |
| `markov_multi_param` | `Multi-Param Markov Chain` | `markov` | `False` | `True` | `False` |

## Causal & Scientific Integrity Guardrails
- `_TorchBaseClassifier.fit` dynamically sizes input dimensions using `X_arr.shape[-1]`.
- `TCNSequenceClassifier`, `TransformerSequenceClassifier`, `BiLSTMAttentionClassifier`, and `MLPMixerTabClassifier` emit calibrated 2-class probabilities via `predict_proba`.
- `MultiTaskSequenceGPUModel` & `MultiTaskDigitAdapter` support both explicit 10-digit labels and derived binary runs cleanly over sequence inputs.
- `XGBoostCUDAWrapper` trains on CUDA when available and transitions safely to CPU inference.
- `ml/classical.py` wraps `svm` models in `CalibratedClassifierCV` for calibrated probabilistic scoring.
- LightGBM runs with CPU Tree Learner (`lightgbm_gpu_available: false`); CatBoost, XGBoost, and all 8 PyTorch neural families execute on RTX CUDA (`xgb_cuda_available: true`, `catboost_gpu_available: true`).
- **Causal Honesty:** All live Next-1 & Next-5 ensemble weights and accuracy/Brier disclosures are evaluated strictly on chronological trailing holdouts (`0.50` binary / `0.10` digit Null baseline disclosed explicitly).
