"""GPU/CUDA Compute Manager, VRAM-aware batch sizing, and cooperative job scheduler."""

from __future__ import annotations

from compute.gpu_manager import (
    ComputeJobRecord,
    GPUComputeManager,
    GPUDeviceSnapshot,
    get_gpu_compute_manager,
)

__all__ = [
    "ComputeJobRecord",
    "GPUComputeManager",
    "GPUDeviceSnapshot",
    "get_gpu_compute_manager",
]
