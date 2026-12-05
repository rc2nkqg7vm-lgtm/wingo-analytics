"""Deep Learning PyTorch CUDA/CPU Model Factory (8 Families: ResNet, TCN, Transformer, BiLSTM+Attn, MLP-Mixer, MultiTask, Autoencoder, VAE)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
from sklearn.preprocessing import StandardScaler

from analytics.gpu_models import (
    AutoencoderAnomalyDetector,
    BiLSTMAttentionClassifier,
    DeepGPUNeuralClassifier,
    KANSequenceClassifier,
    MLPMixerTabClassifier,
    MultiTaskSequenceGPUModel,
    TCNSequenceClassifier,
    TFGatedSequenceClassifier,
    TransformerSequenceClassifier,
    VAEAnomalyDetector,
)


class DeepModelWrapper:
    """Uniform scaled PyTorch CUDA/CPU wrapper implementing fit/predict_proba/save/load."""

    def __init__(
        self,
        *,
        family_id: str,
        display_name: str,
        estimator: Any,
        is_sequence: bool = False,
        is_anomaly: bool = False,
        is_multitask: bool = False,
    ) -> None:
        self.family_id = family_id
        self.display_name = display_name
        self.estimator_ = estimator
        self.is_sequence = is_sequence
        self.is_anomaly = is_anomaly
        self.is_multitask = is_multitask
        self.scaler_ = StandardScaler()
        self.device_executed: str = "cpu"
        self.fallback_reason: Optional[str] = None
        self.parameter_count: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray, X_seq: Optional[np.ndarray] = None) -> "DeepModelWrapper":
        X_arr = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0)
        X_scaled = self.scaler_.fit_transform(X_arr).astype(np.float32)
        y_arr = np.asarray(y, dtype=np.int64)
        if self.is_multitask:
            self.estimator_.fit(X_scaled, y_digit=None, X_seq=X_seq, y_bs=y_arr)
        elif self.is_sequence and X_seq is not None:
            self.estimator_.fit(X_scaled, y_arr, X_seq=X_seq)
        else:
            self.estimator_.fit(X_scaled, y_arr)
        self.device_executed = getattr(self.estimator_, "device_executed", "cpu")
        self.fallback_reason = getattr(self.estimator_, "fallback_reason", None)
        self.parameter_count = int(getattr(self.estimator_, "parameter_count", 0))
        return self

    def predict_proba(self, X: np.ndarray, X_seq: Optional[np.ndarray] = None) -> np.ndarray:
        X_arr = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0)
        X_scaled = self.scaler_.transform(X_arr).astype(np.float32)
        if self.is_multitask:
            return np.asarray(self.estimator_.predict_bs_proba(X_scaled, X_seq=X_seq), dtype=float)
        if self.is_sequence and X_seq is not None:
            return np.asarray(self.estimator_.predict_proba(X_seq), dtype=float)
        if self.is_sequence:
            from analytics.gpu_models import _derive_fallback_seq_from_tabular

            return np.asarray(self.estimator_.predict_proba(_derive_fallback_seq_from_tabular(X_scaled)), dtype=float)
        return np.asarray(self.estimator_.predict_proba(X_scaled), dtype=float)

    def predict(self, X: np.ndarray, X_seq: Optional[np.ndarray] = None) -> np.ndarray:
        return np.argmax(self.predict_proba(X, X_seq=X_seq), axis=1)

    def anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        if not self.is_anomaly or not hasattr(self.estimator_, "anomaly_scores"):
            raise TypeError(f"Model '{self.family_id}' does not support anomaly_scores()")
        X_scaled = self.scaler_.transform(np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0)).astype(np.float32)
        return np.asarray(self.estimator_.anomaly_scores(X_scaled), dtype=float)

    def save_checkpoint(self, path: str | Path) -> Path:
        import os
        import joblib
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if hasattr(self.estimator_, "save_checkpoint"):
            saved = Path(self.estimator_.save_checkpoint(target))
        else:
            import torch
            tmp_pt = target.parent / f"{target.stem}_{os.getpid()}.pt.tmp"
            try:
                net_obj = getattr(self.estimator_, "net_", None)
                state = net_obj.state_dict() if net_obj is not None else {}
                torch.save({"state_dict": state, "device": self.device_executed}, tmp_pt)
                os.replace(tmp_pt, target)
            finally:
                if tmp_pt.exists():
                    tmp_pt.unlink(missing_ok=True)
            saved = target

        meta_path = saved.with_suffix(saved.suffix + ".wrapper.joblib")
        tmp_meta = saved.parent / f"{meta_path.name}_{os.getpid()}.tmp"
        try:
            joblib.dump(
                {
                    "family_id": self.family_id,
                    "display_name": self.display_name,
                    "is_sequence": self.is_sequence,
                    "is_anomaly": self.is_anomaly,
                    "is_multitask": self.is_multitask,
                    "scaler_": self.scaler_,
                    "device_executed": self.device_executed,
                    "fallback_reason": self.fallback_reason,
                    "parameter_count": self.parameter_count,
                },
                tmp_meta,
            )
            os.replace(tmp_meta, meta_path)
        finally:
            if tmp_meta.exists():
                tmp_meta.unlink(missing_ok=True)
        return saved

    def load_checkpoint(self, path: str | Path) -> "DeepModelWrapper":
        import joblib
        target = Path(path)
        if hasattr(self.estimator_, "load_checkpoint"):
            self.estimator_.load_checkpoint(target)
        elif hasattr(self.estimator_, "net_") and self.estimator_.net_ is not None and target.exists():
            import torch
            try:
                ckpt = torch.load(target, map_location="cpu", weights_only=True)
            except Exception:
                ckpt = torch.load(target, map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict) and "state_dict" in ckpt:
                self.estimator_.net_.load_state_dict(ckpt["state_dict"])
        meta_path = target.with_suffix(target.suffix + ".wrapper.joblib")
        if meta_path.exists():
            meta = joblib.load(meta_path)
            if isinstance(meta, dict):
                self.scaler_ = meta.get("scaler_", self.scaler_)
                self.device_executed = meta.get("device_executed", self.device_executed)
                self.fallback_reason = meta.get("fallback_reason", self.fallback_reason)
                self.parameter_count = int(meta.get("parameter_count", self.parameter_count))
        return self


def build_deep_model(
    family_id: str,
    *,
    hyperparams: Optional[dict[str, Any]] = None,
    prefer_gpu: bool = True,
    random_state: int = 42,
) -> DeepModelWrapper:
    """Instantiate any of the 5 PyTorch CUDA/CPU deep architectures."""
    hp = dict(hyperparams or {})
    fid = family_id.lower().strip()
    epochs = int(hp.get("epochs", 10))
    batch_size = int(hp.get("batch_size", 64))
    hidden_dim = int(hp.get("hidden_dim", 96))

    if fid == "deep_resnet":
        est = DeepGPUNeuralClassifier(
            num_classes=2,
            hidden_dim=hidden_dim,
            depth=int(hp.get("depth", 2)),
            dropout=float(hp.get("dropout", 0.25)),
            epochs=epochs,
            batch_size=batch_size,
            prefer_gpu=prefer_gpu,
            random_state=random_state,
        )
        return DeepModelWrapper(family_id=fid, display_name="Deep ResNet (PyTorch)", estimator=est)

    if fid == "deep_tcn":
        est = TCNSequenceClassifier(
            num_classes=2,
            hidden_dim=hidden_dim,
            dropout=float(hp.get("dropout", 0.2)),
            epochs=epochs,
            batch_size=batch_size,
            prefer_gpu=prefer_gpu,
            random_state=random_state,
        )
        return DeepModelWrapper(family_id=fid, display_name="TCN Sequence Net", estimator=est, is_sequence=True)

    if fid == "deep_transformer":
        est = TransformerSequenceClassifier(
            num_classes=2,
            hidden_dim=hidden_dim,
            depth=int(hp.get("depth", 3)),
            num_heads=int(hp.get("num_heads", 4)),
            dropout=float(hp.get("dropout", 0.2)),
            epochs=epochs,
            batch_size=batch_size,
            lr=float(hp.get("lr", 8e-4)),
            prefer_gpu=prefer_gpu,
            random_state=random_state,
        )
        return DeepModelWrapper(family_id=fid, display_name="RoPE Transformer", estimator=est, is_sequence=True)

    if fid == "deep_bilstm_attn":
        est = BiLSTMAttentionClassifier(
            num_classes=2,
            hidden_dim=hidden_dim,
            depth=int(hp.get("depth", 3)),
            dropout=float(hp.get("dropout", 0.2)),
            epochs=epochs,
            batch_size=batch_size,
            lr=float(hp.get("lr", 8e-4)),
            prefer_gpu=prefer_gpu,
            random_state=random_state,
        )
        return DeepModelWrapper(family_id=fid, display_name="BiLSTM Attention (PyTorch)", estimator=est, is_sequence=True)

    if fid == "deep_mlp_mixer":
        est = MLPMixerTabClassifier(
            num_classes=2,
            hidden_dim=hidden_dim,
            depth=int(hp.get("depth", 4)),
            dropout=float(hp.get("dropout", 0.2)),
            epochs=epochs,
            batch_size=batch_size,
            lr=float(hp.get("lr", 8e-4)),
            prefer_gpu=prefer_gpu,
            random_state=random_state,
        )
        return DeepModelWrapper(family_id=fid, display_name="MLP-Mixer TabNet (PyTorch)", estimator=est, is_sequence=False)

    if fid == "deep_multitask_digit":
        est = MultiTaskSequenceGPUModel(
            hidden_dim=hidden_dim,
            depth=int(hp.get("depth", 3)),
            num_heads=int(hp.get("num_heads", 4)),
            dropout=float(hp.get("dropout", 0.22)),
            epochs=epochs,
            batch_size=batch_size,
            lr=float(hp.get("lr", 8e-4)),
            prefer_gpu=prefer_gpu,
            random_state=random_state,
        )
        return DeepModelWrapper(
            family_id=fid,
            display_name="Multi-Task Hybrid (BS+10D)",
            estimator=est,
            is_sequence=True,
            is_multitask=True,
        )

    if fid == "deep_autoencoder":
        est = AutoencoderAnomalyDetector(
            latent_dim=int(hp.get("latent_dim", 16)),
            epochs=epochs,
            batch_size=batch_size,
            prefer_gpu=prefer_gpu,
            random_state=random_state,
        )
        return DeepModelWrapper(family_id=fid, display_name="Autoencoder", estimator=est, is_anomaly=True)

    if fid == "deep_vae":
        est = VAEAnomalyDetector(
            latent_dim=int(hp.get("latent_dim", 12)),
            epochs=epochs,
            batch_size=batch_size,
            prefer_gpu=prefer_gpu,
            random_state=random_state,
        )
        return DeepModelWrapper(family_id=fid, display_name="VAE", estimator=est, is_anomaly=True)

    if fid == "deep_tfgated":
        est = TFGatedSequenceClassifier(
            num_classes=2,
            hidden_dim=hidden_dim,
            depth=int(hp.get("depth", 3)),
            num_heads=int(hp.get("num_heads", 4)),
            dropout=float(hp.get("dropout", 0.2)),
            epochs=epochs,
            batch_size=batch_size,
            lr=float(hp.get("lr", 8e-4)),
            prefer_gpu=prefer_gpu,
            random_state=random_state,
        )
        return DeepModelWrapper(family_id=fid, display_name="Temporal Fusion Gated (PyTorch)", estimator=est, is_sequence=True)

    if fid == "deep_kan":
        est = KANSequenceClassifier(
            num_classes=2,
            hidden_dim=max(64, hidden_dim // 2),
            depth=int(hp.get("depth", 3)),
            grid_size=int(hp.get("grid_size", 5)),
            dropout=float(hp.get("dropout", 0.15)),
            epochs=epochs,
            batch_size=batch_size,
            lr=float(hp.get("lr", 8e-4)),
            prefer_gpu=prefer_gpu,
            random_state=random_state,
        )
        return DeepModelWrapper(family_id=fid, display_name="Kolmogorov-Arnold Network (PyTorch)", estimator=est, is_sequence=True)

    raise KeyError(f"Unknown deep model family: '{family_id}'")
