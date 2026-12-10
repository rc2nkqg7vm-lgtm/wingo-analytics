# GPU, CUDA Acceleration & Compute Orchestration

## Compute & Deep Learning Hardware Modules
- `compute/gpu_manager.py` — `GPUDeviceSnapshot`, `ComputeJobRecord`, `GPUComputeManager` (NVML telemetry via `nvidia-ml-py`, dynamic batch sizing, CUDA availability probing, priority worker scheduler with bounded 200-job history, `pause_job`/`resume_job`/`cancel_job`, `safe_cuda_cleanup`).
- `compute/cuda_graphs.py` — Reusable CUDA Graph capture & replay helpers with eager execution fallback on CPU or uncapturable shapes.
- `compute/shm_ring_buffer.py` — Shared-memory ring buffer utilities for low-copy inter-process numeric draw snapshots.
- `analytics/ml_tiers.py` — Cooperative stop flags (`GPUTrainingStoppedError`, `request_gpu_stop`, `clear_gpu_stop`, `is_gpu_stopped`) and tier mapping (`normalize_ml_scale_tier`).
- `analytics/gpu_models.py` — `_SwiGLUResBlock`, `_TabResAttentionNet`, `_CausalDilatedTCNBlock`, `_CausalRotaryTransformerBlock` (with cached RoPE frequency buffers), `_TorchBaseClassifier` (automatic CUDA OOM fallback), `DeepGPUNeuralClassifier`, `TCNSequenceClassifier`, `TransformerSequenceClassifier`, `BiLSTMAttentionClassifier`, `MLPMixerTabClassifier`, `TemporalFusionGatedClassifier`, `MultiTaskSequenceGPUModel` (CUDA OOM CPU fallback), `AutoencoderAnomalyDetector`, `VAEAnomalyDetector`, `XGBoostCUDAWrapper`, and `TensorMarkov5D`.
- `ml/kan_ode.py` — `KAN_ODE_MultiTaskModel` (Chebyshev polynomial KAN + RK4 ODE).
- `analytics/ml_deep_analyzer.py` — `run_deep_ml_evaluation_analysis`.

## Probed Host Hardware Baseline (`probe_gpu_capabilities(run_library_smoke=True)`)

| Field | Host Hardware Baseline |
|---|---|
| `device_name` | `NVIDIA GeForce RTX 3050 Laptop GPU` |
| `vram_total_mb` | `4096.0` |
| `cuda_version` | `12.6` |
| `torch_version` | `2.14.1+cu126` |
| `amp_supported` | `True` (when CUDA device present) |
| `xgb_cuda_available` | `True` (when CUDA build active) |
| `catboost_gpu_available` | `True` (when CUDA device present) |
| `lightgbm_gpu_available` | `False` (`CPU_ONLY` by design on standard wheels) |

## Scale Tiers (`ML_SCALE_TIERS`)
| Tier / Mode | Configuration | Live Ensemble Scope |
|---|---|---|
| `default` / `standard` | `hidden_dim=192`, `depth=3`, `epochs=18`, `seq_epochs=20`, `xgb_estimators=300` | `5` core families |
| `pro` | `hidden_dim=320`, `depth=5`, `epochs=30`, `seq_epochs=34`, `xgb_estimators=520` | `18` families |
| `high_performance` / `scaled_high` | `hidden_dim=512`, `depth=6`, `epochs=44`, `seq_epochs=48`, `xgb_estimators=840` | All `24` `MODEL_CATALOG` families |
| `fast` | `hidden_dim=64`, `depth=2`, `epochs=8`, `seq_epochs=10`, `xgb_estimators=100` | CLI / CI fast verification |
