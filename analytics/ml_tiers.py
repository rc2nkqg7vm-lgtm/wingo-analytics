"""Shared ML scale tier definitions and thread-safe GPU cancellation controls."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

_GPU_STOP_EVENT = threading.Event()
_STOP_MARKER_PATH = Path(__file__).resolve().parent.parent / "logs" / ".stop_all"


class GPUTrainingStoppedError(RuntimeError):
    """Raised cooperatively when a user/scheduler stop cancels GPU training."""


def request_gpu_stop() -> None:
    _GPU_STOP_EVENT.set()
    try:
        _STOP_MARKER_PATH.parent.mkdir(parents=True, exist_ok=True)
        _STOP_MARKER_PATH.touch(exist_ok=True)
    except Exception:
        pass


def clear_gpu_stop() -> None:
    _GPU_STOP_EVENT.clear()
    try:
        if _STOP_MARKER_PATH.exists():
            _STOP_MARKER_PATH.unlink(missing_ok=True)
    except Exception:
        pass


def is_gpu_stopped() -> bool:
    if _GPU_STOP_EVENT.is_set():
        return True
    try:
        if _STOP_MARKER_PATH.exists():
            return True
    except Exception:
        pass
    return False


USER_GPU_MODES: tuple[str, ...] = ("default", "pro", "high_performance")

ML_SCALE_TIERS: dict[str, dict[str, Any]] = {
    "fast": {
        "label": "Fast Verification Tier",
        "hidden_dim": 64,
        "depth": 2,
        "epochs": 3,
        "seq_epochs": 4,
        "tree_estimators": 40,
        "xgb_estimators": 50,
        "max_depth": 3,
        "num_heads": 2,
        "dropout": 0.2,
        "lr": 1e-3,
        "markov_max_order": 3,
    },
    "default": {
        "label": "Default (Balanced RTX 3050 CUDA)",
        "hidden_dim": 128,
        "depth": 2,
        "epochs": 5,
        "seq_epochs": 6,
        "tree_estimators": 80,
        "xgb_estimators": 100,
        "max_depth": 4,
        "num_heads": 2,
        "dropout": 0.2,
        "lr": 9e-4,
        "markov_max_order": 4,
    },
    "standard": {
        "label": "Standard Research (RTX 3050 CUDA)",
        "hidden_dim": 128,
        "depth": 2,
        "epochs": 5,
        "seq_epochs": 6,
        "tree_estimators": 80,
        "xgb_estimators": 100,
        "max_depth": 4,
        "num_heads": 2,
        "dropout": 0.2,
        "lr": 9e-4,
        "markov_max_order": 4,
    },
    "pro": {
        "label": "Pro Mode (Deep RTX 3050 CUDA + AMP)",
        "hidden_dim": 192,
        "depth": 3,
        "epochs": 8,
        "seq_epochs": 10,
        "tree_estimators": 120,
        "xgb_estimators": 150,
        "max_depth": 5,
        "num_heads": 4,
        "dropout": 0.2,
        "lr": 7e-4,
        "markov_max_order": 5,
    },
    "high_performance": {
        "label": "High Performance (Max RTX 3050 Raw Power)",
        "hidden_dim": 256,
        "depth": 3,
        "epochs": 12,
        "seq_epochs": 14,
        "tree_estimators": 160,
        "xgb_estimators": 200,
        "max_depth": 6,
        "num_heads": 4,
        "dropout": 0.18,
        "lr": 5e-4,
        "markov_max_order": 5,
    },
    "scaled_high": {
        "label": "Scaled High Capacity (Max RTX 3050 Raw Power)",
        "hidden_dim": 256,
        "depth": 3,
        "epochs": 12,
        "seq_epochs": 14,
        "tree_estimators": 160,
        "xgb_estimators": 200,
        "max_depth": 6,
        "num_heads": 4,
        "dropout": 0.18,
        "lr": 5e-4,
        "markov_max_order": 5,
    },
}


def normalize_ml_scale_tier(scale_tier: str | None) -> str:
    key = str(scale_tier or "default").strip().lower().replace(" ", "_")
    if key in ML_SCALE_TIERS:
        return key
    if "fast" in key or "lite" in key:
        return "fast"
    if "pro" in key:
        return "pro"
    if "high" in key or "max" in key or "deep" in key or "ultra" in key:
        return "high_performance"
    if "standard" in key:
        return "standard"
    return "default"


def build_family_hyperparams(
    scale_tier: str | None,
    family_id: str,
    *,
    markov_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return scaled hyperparameters for a model family honoring RTX 3050 tier settings."""
    tier_key = normalize_ml_scale_tier(scale_tier)
    cfg = ML_SCALE_TIERS[tier_key]
    fid = family_id.lower().strip()
    is_seq = fid in {"deep_tcn", "deep_transformer", "deep_bilstm_attn", "deep_multitask_digit", "deep_tfgated", "deep_kan"}
    hp: dict[str, Any] = {
        "hidden_dim": int(cfg["hidden_dim"]),
        "depth": int(cfg["depth"]),
        "epochs": int(cfg["seq_epochs"] if is_seq else cfg["epochs"]),
        "num_heads": int(cfg["num_heads"]),
        "dropout": float(cfg["dropout"]),
        "lr": float(cfg["lr"]),
        "n_estimators": int(cfg["xgb_estimators"] if fid in {"xgboost", "catboost"} else cfg["tree_estimators"]),
        "iterations": int(cfg["xgb_estimators"]),
        "max_depth": int(cfg["max_depth"]),
        "grid_size": 5,
        "latent_dim": max(16, int(cfg["hidden_dim"]) // 8),
        "max_order": int((markov_config or {}).get("max_order", cfg["markov_max_order"])),
        "alpha": float((markov_config or {}).get("alpha", 1.25)),
        "decay_halflife": int((markov_config or {}).get("decay_halflife", 600)),
        "temperature": float((markov_config or {}).get("temperature", 1.0)),
    }
    return hp
