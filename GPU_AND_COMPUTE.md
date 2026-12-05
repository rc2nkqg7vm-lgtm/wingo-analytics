# GPU, CUDA Acceleration & Compute Orchestration

## Compute & Deep Learning Hardware Modules
### `compute/gpu_manager.py` (452 lines)
- Class `GPUDeviceSnapshot` (L25): `to_dict`
- Class `ComputeJobRecord` (L46): `to_dict`
- Class `GPUComputeManager` (L181): `__init__`, `get_hardware_snapshot`, `recommend_batch_size`, `resolve_execution_device`, `ensure_worker_started`, `shutdown`, `submit_job`, `_run_scheduler_loop`, `_execute_single_job`, `pause_job`, `resume_job`, `cancel_job`
- Top-level functions: `probe_gpu_capabilities` (L69), `get_gpu_compute_manager` (L447)
### `analytics/ml_tiers.py` (66 lines)
- Class `GPUTrainingStoppedError` (L11)
- Top-level functions: `request_gpu_stop` (L15), `clear_gpu_stop` (L19), `is_gpu_stopped` (L23), `normalize_ml_scale_tier` (L58)
### `analytics/gpu_models.py` (956 lines)
- Class `_SwiGLUResBlock` (L173): `__init__`, `forward`
- Class `_TabResAttentionNet` (L188): `__init__`, `forward`
- Class `_CausalDilatedTCNBlock` (L212): `__init__`, `forward`
- Class `_CausalRotaryTransformerBlock` (L231): `__init__`, `forward`
- Class `_TorchBaseClassifier` (L265): `__init__`, `_build_net`, `fit`, `_train_on_device`, `predict_proba`, `predict`, `save_checkpoint`, `load_checkpoint`
- Class `DeepGPUNeuralClassifier` (L389): `__init__`, `_build_net`
- Class `_StandaloneTCNNet` (L428): `__init__`, `forward`
- Class `TCNSequenceClassifier` (L447): `__init__`, `_build_net`, `fit`, `_fit_3d`, `predict_proba`
- Class `_StandaloneRoPETransformerNet` (L489): `__init__`, `forward`
- Class `TransformerSequenceClassifier` (L508): `__init__`, `_build_net`, `fit`, `predict_proba`
- Class `_DualBranchSeqHybridNet` (L554): `__init__`, `forward`
- Class `MultiTaskSequenceGPUModel` (L578): `__init__`, `fit`, `predict_multitask`, `predict_bs_proba`, `predict_proba`, `predict`
- Class `MultiTaskBinaryAdapter` (L667): `__init__`, `predict_proba`, `predict`
- Class `MultiTaskDigitAdapter` (L680): `__init__`, `predict_proba`, `predict`
- Class `_AutoencoderNet` (L699): `__init__`, `forward`
- Class `AutoencoderAnomalyDetector` (L710): `__init__`, `fit`, `anomaly_scores`, `predict_proba`, `predict`
- Class `_VAENet` (L783): `__init__`, `forward`
- Class `VAEAnomalyDetector` (L801): `__init__`, `fit`, `anomaly_scores`, `predict_proba`, `predict`
- Class `XGBoostCUDAWrapper` (L882): `__init__`, `fit`, `predict_proba`, `predict`
- Top-level functions: `get_gpu_accelerator_info` (L32), `_check_stop` (L54), `_select_device` (L61), `count_estimator_parameters` (L69), `build_causal_sequence_windows` (L108), `_derive_fallback_seq_from_tabular` (L153), `_apply_rope` (L203)
### `analytics/ml_deep_analyzer.py` (67 lines)
- Top-level functions: `run_deep_ml_evaluation_analysis` (L25)
### `services/system_monitor.py` (267 lines)
- Top-level functions: `reset_system_monitor` (L39), `new_correlation_id` (L51), `inc_counter` (L55), `record_latency` (L60), `record_error_event` (L67), `record_inference_event` (L80), `_quantiles` (L109), `_collect_nvml_gpu_metrics` (L128), `_collect_resource_metrics` (L169), `get_system_snapshot` (L212), `render_prometheus_metrics` (L232)

## Probed Host Hardware Snapshot (`probe_gpu_capabilities(run_library_smoke=True)`)

| Field | Observed Value |
|---|---|
| `cuda_available` | `True` |
| `device_name` | `NVIDIA GeForce RTX 3050 Laptop GPU` |
| `device_index` | `0` |
| `vram_total_mb` | `4096.0` |
| `vram_free_mb` | `3962.0` |
| `vram_used_mb` | `134.0` |
| `gpu_util_pct` | `0.0` |
| `temperature_c` | `50` |
| `cuda_version` | `12.6` |
| `torch_version` | `2.14.1+cu126` |
| `amp_supported` | `True` |
| `xgb_cuda_available` | `True` |
| `catboost_gpu_available` | `True` |
| `lightgbm_gpu_available` | `False` |

- **PyTorch / NVML Stack:** `torch==2.14.1+cu126`, `nvidia-ml-py==13.615.71`, `xgboost==3.4.1`, `catboost==1.2.10`.
- **LightGBM Note:** `lightgbm==4.7.0` runs as `CPU_ONLY` (`device_type='cpu'`) by design while PyTorch and XGBoost run on CUDA (`XGBoostCUDAWrapper`).

## Scale Tiers & User GPU Power Modes (`ML_SCALE_TIERS`)
| Tier / Mode | Configuration |
|---|---|
| `default` / `standard` | `{"label": "Default (Balanced RTX 3050 CUDA)", "hidden_dim": 192, "depth": 3, "epochs": 18, "seq_epochs": 20, "tree_estimators": 220, "xgb_estimators": 300, "max_depth": 6, "num_heads": 4, "markov_max_order": 5}` |
| `pro` | `{"label": "Pro Mode (Deep RTX 3050 CUDA + AMP)", "hidden_dim": 320, "depth": 5, "epochs": 30, "seq_epochs": 34, "tree_estimators": 400, "xgb_estimators": 520, "max_depth": 7, "num_heads": 8, "markov_max_order": 5}` |
| `high_performance` / `scaled_high` | `{"label": "High Performance (Max RTX 3050 Raw Power)", "hidden_dim": 512, "depth": 6, "epochs": 44, "seq_epochs": 48, "tree_estimators": 640, "xgb_estimators": 840, "max_depth": 8, "num_heads": 8, "markov_max_order": 6}` |
| `fast` | `{"label": "Fast Verification Tier", "hidden_dim": 64, "depth": 2, "epochs": 8, "seq_epochs": 10, "tree_estimators": 80, "xgb_estimators": 100, "max_depth": 4, "num_heads": 4, "markov_max_order": 3}` |

Additional high-capacity CUDA neural families added in `analytics/gpu_models.py`: `BiLSTMAttentionClassifier` (bidirectional LSTM + multi-head self-attention + AMP) and `MLPMixerTabClassifier` (gated residual token/channel mixer + AMP), plus `compute_gpu_live_report` vectorized CUDA statistical scanner in `ml/live_predictor.py`.
Cooperative cancellation and Stop-All / Kill-Switch worker shutdown are enforced via `GPUTrainingStoppedError` (`analytics/ml_tiers.py`) and `operations/process_control.py`.
