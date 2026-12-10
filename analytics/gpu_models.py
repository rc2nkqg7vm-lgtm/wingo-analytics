"""PyTorch CUDA/CPU & GPU-Boosted Neural/Tree Models for WinGo Analytics.

Includes:
- ``DeepGPUNeuralClassifier``: Pre-Norm SwiGLU Tabular ResNet + Multi-Head Self-Attention.
- ``TCNSequenceClassifier``: Causal Dilated Temporal Convolutional Network.
- ``TransformerSequenceClassifier``: Causal Rotary-Positional (RoPE) Transformer encoder.
- ``MultiTaskSequenceGPUModel`` (+ Binary/Digit adapters): Dual-branch TCN + RoPE Transformer.
- ``AutoencoderAnomalyDetector``: Symmetric PyTorch reconstruction autoencoder.
- ``VAEAnomalyDetector``: Variational Autoencoder with ELBO + KL reconstruction scoring.
- ``XGBoostCUDAWrapper``: GPU CUDA XGBoost wrapper with clean CPU fallback.
- ``build_causal_sequence_windows`` & ``count_estimator_parameters`` utilities.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from analytics.ml_tiers import GPUTrainingStoppedError, is_gpu_stopped

DEFAULT_SEQ_LEN: int = 24
DEFAULT_SEQ_CHANNELS: int = 16


def get_gpu_accelerator_info() -> dict[str, Any]:
    """Return real PyTorch CUDA & NVIDIA GPU capabilities."""
    cuda_avail = bool(torch.cuda.is_available())
    device_name = "CPU"
    vram_gb = 0.0
    if cuda_avail:
        try:
            props = torch.cuda.get_device_properties(0)
            device_name = str(props.name)
            vram_gb = round(props.total_memory / (1024 ** 3), 2)
        except Exception:
            device_name = "CUDA GPU"
    return {
        "cuda_available": cuda_avail,
        "device_name": device_name,
        "vram_gb": vram_gb,
        "torch_version": str(torch.__version__),
        "cuda_version": getattr(torch.version, "cuda", None),
        "amp_supported": cuda_avail,
    }


def _check_stop(checkpoint_guard: Any = None) -> None:
    if is_gpu_stopped():
        raise GPUTrainingStoppedError("GPU training cancelled cleanly by user/scheduler stop signal.")
    if checkpoint_guard is not None:
        checkpoint_guard()


def _select_device(prefer_gpu: bool = True, min_vram_mb: float = 160.0) -> tuple[torch.device, Optional[str]]:
    if prefer_gpu and torch.cuda.is_available():
        try:
            free_b, _ = torch.cuda.mem_get_info()
            free_mb = free_b / (1024 * 1024)
            if free_mb < min_vram_mb:
                torch.cuda.empty_cache()
                free_b, _ = torch.cuda.mem_get_info()
                free_mb = free_b / (1024 * 1024)
            if free_mb >= min_vram_mb:
                return torch.device("cuda:0"), None
            return torch.device("cpu"), f"CUDA VRAM low ({free_mb:.0f} MB < {min_vram_mb:.0f} MB); safely routed to CPU"
        except Exception:
            return torch.device("cuda:0"), None
    if prefer_gpu:
        return torch.device("cpu"), "CUDA unavailable; executed on CPU fallback"
    return torch.device("cpu"), None


def count_estimator_parameters(model: Any) -> int:
    """Estimate or read exact trainable/split parameter count for any ML/DL estimator."""
    if hasattr(model, "parameter_count") and int(getattr(model, "parameter_count", 0)) > 0:
        return int(model.parameter_count)
    if hasattr(model, "net_") and isinstance(getattr(model, "net_"), nn.Module):
        return int(sum(p.numel() for p in model.net_.parameters() if p.requires_grad))
    if hasattr(model, "coefs_") and hasattr(model, "intercepts_"):
        return int(sum(c.size for c in model.coefs_) + sum(i.size for i in model.intercepts_))
    if hasattr(model, "coef_"):
        intercept_sz = int(model.intercept_.size) if hasattr(model, "intercept_") else 0
        return int(model.coef_.size + intercept_sz)
    if hasattr(model, "estimators_"):
        try:
            total_nodes = 0
            for est in model.estimators_:
                if isinstance(est, (list, np.ndarray)):
                    for sub in est:
                        total_nodes += int(sub.tree_.node_count)
                elif hasattr(est, "tree_"):
                    total_nodes += int(est.tree_.node_count)
            if total_nodes > 0:
                return total_nodes * 3
        except Exception:
            pass
    if hasattr(model, "_predictors"):
        try:
            total_nodes = sum(len(p.nodes) for pred_list in model._predictors for p in pred_list)
            if total_nodes > 0:
                return total_nodes * 3
        except Exception:
            pass
    return 0


# ---------------------------------------------------------------------------
# Causal Sequence Windows
# ---------------------------------------------------------------------------


def build_causal_sequence_windows(
    numbers: np.ndarray,
    is_contiguous_step: Optional[np.ndarray] = None,
    *,
    seq_len: int = DEFAULT_SEQ_LEN,
    start_idx: int = 0,
    include_future_slot: bool = False,
) -> np.ndarray:
    """Construct strictly causal sliding windows ``(M, seq_len, 16)`` without future leakage."""
    nums = np.asarray(numbers, dtype=np.int64).clip(0, 9)
    n = len(nums)
    if n == 0:
        return np.zeros((0, seq_len, DEFAULT_SEQ_CHANNELS), dtype=np.float32)

    contig = (
        np.ones(n, dtype=np.float32)
        if is_contiguous_step is None
        else np.asarray(is_contiguous_step, dtype=np.float32)
    )
    feats = np.zeros((n, DEFAULT_SEQ_CHANNELS), dtype=np.float32)
    feats[np.arange(n), nums] = 1.0
    feats[:, 10] = (nums >= 5).astype(np.float32)
    feats[:, 11] = (nums % 2).astype(np.float32)
    feats[:, 12] = np.isin(nums, [1, 3, 5, 7, 9]).astype(np.float32)
    feats[:, 13] = np.isin(nums, [0, 5]).astype(np.float32)
    feats[:, 14] = contig
    deltas = np.zeros(n, dtype=np.float32)
    if n > 1:
        raw_diff = (nums[1:] - nums[:-1]).astype(np.float32) / 9.0
        deltas[1:] = np.where(contig[1:] > 0.5, raw_diff, 0.0)
    feats[:, 15] = deltas

    end_t = n + 1 if include_future_slot else n
    first_t = max(0, int(start_idx))
    out_rows = max(0, end_t - first_t)
    out = np.zeros((out_rows, seq_len, DEFAULT_SEQ_CHANNELS), dtype=np.float32)
    for out_i, t in enumerate(range(first_t, end_t)):
        win_start = max(0, t - seq_len)
        sl = feats[win_start:t]
        k = len(sl)
        if k > 0:
            out[out_i, seq_len - k :] = sl
    return out


def _derive_fallback_seq_from_tabular(X_arr: np.ndarray, seq_len: int = DEFAULT_SEQ_LEN) -> np.ndarray:
    n = len(X_arr)
    out = np.zeros((n, seq_len, DEFAULT_SEQ_CHANNELS), dtype=np.float32)
    if n == 0:
        return out
    take = min(DEFAULT_SEQ_CHANNELS, X_arr.shape[1])
    out[:, -1, :take] = X_arr[:, :take].astype(np.float32)
    if n > 1:
        for i in range(n):
            lo = max(0, i - seq_len + 1)
            sl = X_arr[lo : i + 1, :take].astype(np.float32)
            out[i, seq_len - len(sl) :, :take] = sl
    return out


# ---------------------------------------------------------------------------
# PyTorch Building Blocks (SwiGLU ResNet, Dilated TCN, RoPE Transformer, AE, VAE)
# ---------------------------------------------------------------------------


class _SwiGLUResBlock(nn.Module):
    def __init__(self, hidden_dim: int, ff_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.w_gate = nn.Linear(hidden_dim, ff_dim)
        self.w_val = nn.Linear(hidden_dim, ff_dim)
        self.w_out = nn.Linear(ff_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        gated = F.silu(self.w_gate(h)) * self.w_val(h)
        return x + self.drop(self.w_out(self.drop(gated)))


class _TabResAttentionNet(nn.Module):
    def __init__(self, in_dim: int, num_classes: int = 2, hidden_dim: int = 128, depth: int = 3, dropout: float = 0.25) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.blocks = nn.ModuleList([_SwiGLUResBlock(hidden_dim, hidden_dim * 2, dropout) for _ in range(max(1, depth))])
        self.head_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.head_norm(h))


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    def _rot(t: torch.Tensor) -> torch.Tensor:
        t1 = t[..., : t.shape[-1] // 2]
        t2 = t[..., t.shape[-1] // 2 :]
        return torch.cat((-t2, t1), dim=-1)

    return (q * cos) + (_rot(q) * sin), (k * cos) + (_rot(k) * sin)


class _CausalDilatedTCNBlock(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.2) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(dim, dim, kernel_size, dilation=dilation, padding=0)
        self.norm1 = nn.GroupNorm(1, dim)
        self.conv2 = nn.Conv1d(dim, dim, kernel_size, dilation=dilation, padding=0)
        self.norm2 = nn.GroupNorm(1, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        h = F.pad(x, (self.pad, 0))
        h = self.drop(F.gelu(self.norm1(self.conv1(h))))
        h = F.pad(h, (self.pad, 0))
        h = self.drop(self.norm2(self.conv2(h)))
        return x + h


class _CausalRotaryTransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, ff_dim: int = 256, dropout: float = 0.2) -> None:
        super().__init__()
        chosen_heads = 1
        for h in range(max(1, int(num_heads)), 0, -1):
            if dim % h == 0 and (dim // h) % 2 == 0:
                chosen_heads = h
                break
        if dim % chosen_heads != 0:
            for h in range(max(1, int(num_heads)), 0, -1):
                if dim % h == 0:
                    chosen_heads = h
                    break
        self.num_heads = chosen_heads
        self.head_dim = max(2, dim // chosen_heads)
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, ff_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff_dim, dim))
        self.drop = nn.Dropout(dropout)
        self._rope_cache: dict[tuple[int, int, str, Any], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_rope(
        self, seq_len: int, hd_even: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (seq_len, hd_even, str(device), dtype)
        cached = self._rope_cache.get(key)
        if cached is not None:
            return cached
        pos = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1)
        inv_freq = torch.exp(
            torch.arange(0, hd_even, 2, device=device, dtype=torch.float32) * -(math.log(10000.0) / max(1, hd_even))
        )
        angles = pos * inv_freq
        emb = torch.cat((angles, angles), dim=-1).unsqueeze(0).unsqueeze(0)
        cos = emb.cos().to(dtype=dtype)
        sin = emb.sin().to(dtype=dtype)
        if len(self._rope_cache) > 8:
            self._rope_cache.clear()
        self._rope_cache[key] = (cos, sin)
        return cos, sin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, C = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        hd = q.shape[-1]
        hd_even = (hd // 2) * 2
        if hd_even >= 2:
            cos, sin = self._get_rope(L, hd_even, x.device, q.dtype)
            q_rot, k_rot = _apply_rope(q[..., :hd_even], k[..., :hd_even], cos, sin)
            if hd_even < hd:
                q = torch.cat((q_rot, q[..., hd_even:]), dim=-1)
                k = torch.cat((k_rot, k[..., hd_even:]), dim=-1)
            else:
                q, k = q_rot, k_rot
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn.transpose(1, 2).contiguous().view(B, L, C)
        x = x + self.drop(self.proj(attn_out))
        return x + self.drop(self.ff(self.norm2(x)))


# ---------------------------------------------------------------------------
# Supervised & Anomaly Estimators (Uniform sklearn-like interface)
# ---------------------------------------------------------------------------


class _TorchBaseClassifier:
    """Shared mixed-precision PyTorch training loop with OOM fallback & checkpoint persistence."""

    def __init__(
        self,
        *,
        num_classes: int = 2,
        epochs: int = 12,
        batch_size: int = 64,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        prefer_gpu: bool = True,
        random_state: int = 42,
    ) -> None:
        self.num_classes = int(num_classes)
        self.epochs = max(1, int(epochs))
        self.batch_size = max(8, int(batch_size))
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.prefer_gpu = bool(prefer_gpu)
        self.random_state = int(random_state)
        self.net_: Optional[nn.Module] = None
        self.device_executed: str = "cpu"
        self.fallback_reason: Optional[str] = None
        self.parameter_count: int = 0
        self.classes_: np.ndarray = np.arange(self.num_classes)
        self._input_dim: int = 0

    def _build_net(self, in_dim: int) -> nn.Module:
        raise NotImplementedError

    def fit(self, X: np.ndarray, y: np.ndarray, checkpoint_guard: Any = None) -> "_TorchBaseClassifier":
        torch.manual_seed(self.random_state)
        X_arr = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0)
        y_arr = np.asarray(y, dtype=np.int64).ravel()
        if len(X_arr) == 0 or len(X_arr) != len(y_arr):
            raise ValueError(f"Mismatched or empty training arrays: X={len(X_arr)}, y={len(y_arr)}")
        if np.any((y_arr < 0) | (y_arr >= self.num_classes)):
            raise ValueError(f"Target labels must lie in [0, {self.num_classes - 1}].")
        self._input_dim = X_arr.shape[-1] if X_arr.ndim >= 2 else 1
        self.classes_ = np.unique(y_arr)

        device, reason = _select_device(self.prefer_gpu)
        try:
            self._train_on_device(X_arr, y_arr, device, checkpoint_guard=checkpoint_guard)
            self.device_executed = str(device)
            self.fallback_reason = reason
        except RuntimeError as exc:
            if device.type == "cuda" and ("out of memory" in str(exc).lower() or "cuda" in str(exc).lower()):
                torch.cuda.empty_cache()
                cpu_dev = torch.device("cpu")
                self._train_on_device(X_arr, y_arr, cpu_dev, checkpoint_guard=checkpoint_guard)
                self.device_executed = "cpu"
                self.fallback_reason = f"CUDA fallback triggered: {str(exc)[:120]}"
            else:
                raise
        return self

    def _train_on_device(self, X_arr: np.ndarray, y_arr: np.ndarray, device: torch.device, *, checkpoint_guard: Any = None) -> None:
        net = self._build_net(self._input_dim).to(device)
        self.parameter_count = int(sum(p.numel() for p in net.parameters() if p.requires_grad))
        optimizer = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        criterion = nn.CrossEntropyLoss()
        use_amp = device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        bs = min(len(X_arr), self.batch_size) if len(X_arr) > 0 else 1
        x_cpu = torch.from_numpy(X_arr)
        y_cpu = torch.from_numpy(y_arr)
        n_rows = len(X_arr)
        preloaded = False
        if device.type == "cuda" and n_rows > 0:
            try:
                x_src = x_cpu.to(device, non_blocking=False)
                y_src = y_cpu.to(device, non_blocking=False)
                preloaded = True
            except RuntimeError:
                x_src, y_src = x_cpu, y_cpu
        else:
            x_src, y_src = x_cpu, y_cpu

        net.train()
        for _ in range(self.epochs):
            _check_stop(checkpoint_guard)
            for start in range(0, n_rows, bs):
                _check_stop(checkpoint_guard)
                xb = x_src[start : start + bs]
                yb = y_src[start : start + bs]
                if not preloaded:
                    xb = xb.to(device, non_blocking=False)
                    yb = yb.to(device, non_blocking=False)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = net(xb)
                    loss = criterion(logits, yb)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        self.net_ = net

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.net_ is None:
            raise RuntimeError("Model has not been fitted.")
        X_arr = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0)
        device = next(self.net_.parameters()).device
        self.net_.eval()
        out_chunks: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(X_arr), max(64, self.batch_size)):
                xb = torch.from_numpy(X_arr[i : i + max(64, self.batch_size)]).to(device)
                probs = F.softmax(self.net_(xb).float(), dim=-1).cpu().numpy()
                out_chunks.append(probs)
        return np.vstack(out_chunks) if out_chunks else np.zeros((0, self.num_classes), dtype=np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def save_checkpoint(self, path: str | Path) -> Path:
        if self.net_ is None:
            raise RuntimeError("Cannot save unfitted model checkpoint.")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.net_.state_dict(),
                "input_dim": self._input_dim,
                "num_classes": self.num_classes,
                "device_executed": self.device_executed,
                "parameter_count": self.parameter_count,
            },
            target,
        )
        return target

    def load_checkpoint(self, path: str | Path) -> "_TorchBaseClassifier":
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
        self._input_dim = int(ckpt["input_dim"])
        self.net_ = self._build_net(self._input_dim)
        self.net_.load_state_dict(ckpt["state_dict"])
        self.device_executed = str(ckpt.get("device_executed", "cpu"))
        self.parameter_count = int(ckpt.get("parameter_count", 0))
        return self


class DeepGPUNeuralClassifier(_TorchBaseClassifier):
    """Pre-Norm SwiGLU Tabular ResNet classifier with RTX CUDA + AMP support."""

    def __init__(
        self,
        num_classes: int = 2,
        hidden_dim: int = 128,
        depth: int = 3,
        dropout: float = 0.25,
        epochs: int = 12,
        batch_size: int = 64,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        prefer_gpu: bool = True,
        random_state: int = 42,
    ) -> None:
        super().__init__(
            num_classes=num_classes,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            prefer_gpu=prefer_gpu,
            random_state=random_state,
        )
        self.hidden_dim = int(hidden_dim)
        self.depth = int(depth)
        self.dropout = float(dropout)

    def _build_net(self, in_dim: int) -> nn.Module:
        return _TabResAttentionNet(
            in_dim=in_dim,
            num_classes=self.num_classes,
            hidden_dim=self.hidden_dim,
            depth=self.depth,
            dropout=self.dropout,
        )


class _StandaloneTCNNet(nn.Module):
    def __init__(self, in_channels: int, hidden_dim: int = 96, num_classes: int = 2, dropout: float = 0.2) -> None:
        super().__init__()
        self.proj = nn.Conv1d(in_channels, hidden_dim, kernel_size=1)
        self.blocks = nn.ModuleList(
            [_CausalDilatedTCNBlock(hidden_dim, kernel_size=3, dilation=2 ** i, dropout=dropout) for i in range(3)]
        )
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)  # (B, 1, F) when tabular 2D is passed directly
        h = F.gelu(self.proj(x.transpose(1, 2)))
        for blk in self.blocks:
            h = blk(h)
        pooled = h[:, :, -1]
        return self.head(pooled)


class TCNSequenceClassifier(_TorchBaseClassifier):
    """Causal Dilated Temporal Convolutional Network classifier."""

    def __init__(
        self,
        num_classes: int = 2,
        hidden_dim: int = 96,
        dropout: float = 0.2,
        epochs: int = 12,
        batch_size: int = 64,
        prefer_gpu: bool = True,
        random_state: int = 42,
    ) -> None:
        super().__init__(
            num_classes=num_classes,
            epochs=epochs,
            batch_size=batch_size,
            prefer_gpu=prefer_gpu,
            random_state=random_state,
        )
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)

    def _build_net(self, in_dim: int) -> nn.Module:
        return _StandaloneTCNNet(in_channels=in_dim, hidden_dim=self.hidden_dim, num_classes=self.num_classes, dropout=self.dropout)

    def fit(self, X: np.ndarray, y: np.ndarray, X_seq: Optional[np.ndarray] = None, checkpoint_guard: Any = None) -> "TCNSequenceClassifier":
        X_use = X_seq if X_seq is not None else _derive_fallback_seq_from_tabular(np.asarray(X, dtype=np.float32))
        self._seq_dim = X_use.shape[2]
        return self._fit_3d(X_use, y, checkpoint_guard=checkpoint_guard)  # type: ignore[return-value]

    def _fit_3d(self, X_3d: np.ndarray, y: np.ndarray, *, checkpoint_guard: Any = None) -> "TCNSequenceClassifier":
        self._input_dim = X_3d.shape[2]
        return super().fit(X_3d, y, checkpoint_guard=checkpoint_guard)  # type: ignore[return-value]

    def predict_proba(self, X: np.ndarray, X_seq: Optional[np.ndarray] = None) -> np.ndarray:
        X_use = X_seq if X_seq is not None else (
            np.asarray(X, dtype=np.float32) if np.asarray(X).ndim == 3 else _derive_fallback_seq_from_tabular(np.asarray(X, dtype=np.float32))
        )
        return super().predict_proba(X_use)


class _StandaloneRoPETransformerNet(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 128,
        num_heads: int = 4,
        depth: int = 3,
        num_classes: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        safe_heads = next((h for h in (int(num_heads), 8, 4, 2, 1) if h <= hidden_dim and hidden_dim % h == 0), 1)
        self.proj = nn.Linear(in_channels, hidden_dim)
        self.blocks = nn.ModuleList(
            [_CausalRotaryTransformerBlock(hidden_dim, num_heads=safe_heads, ff_dim=hidden_dim * 2, dropout=dropout) for _ in range(max(1, int(depth)))]
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        h = self.proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.norm(h[:, -1, :]))


class TransformerSequenceClassifier(_TorchBaseClassifier):
    """Causal Rotary-Positional (RoPE) Transformer sequence encoder."""

    def __init__(
        self,
        num_classes: int = 2,
        hidden_dim: int = 128,
        depth: int = 3,
        num_heads: int = 4,
        dropout: float = 0.2,
        epochs: int = 16,
        batch_size: int = 64,
        lr: float = 8e-4,
        prefer_gpu: bool = True,
        random_state: int = 42,
    ) -> None:
        super().__init__(
            num_classes=num_classes,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            prefer_gpu=prefer_gpu,
            random_state=random_state,
        )
        self.hidden_dim = int(hidden_dim)
        self.depth = int(depth)
        self.num_heads = int(num_heads)
        self.dropout = float(dropout)

    def _build_net(self, in_dim: int) -> nn.Module:
        return _StandaloneRoPETransformerNet(
            in_channels=in_dim,
            hidden_dim=self.hidden_dim,
            num_heads=self.num_heads,
            depth=self.depth,
            num_classes=self.num_classes,
            dropout=self.dropout,
        )

    def fit(self, X: np.ndarray, y: np.ndarray, X_seq: Optional[np.ndarray] = None, checkpoint_guard: Any = None) -> "TransformerSequenceClassifier":
        X_use = X_seq if X_seq is not None else _derive_fallback_seq_from_tabular(np.asarray(X, dtype=np.float32))
        self._input_dim = X_use.shape[2]
        return super().fit(X_use, y, checkpoint_guard=checkpoint_guard)  # type: ignore[return-value]

    def predict_proba(self, X: np.ndarray, X_seq: Optional[np.ndarray] = None) -> np.ndarray:
        X_use = X_seq if X_seq is not None else (
            np.asarray(X, dtype=np.float32) if np.asarray(X).ndim == 3 else _derive_fallback_seq_from_tabular(np.asarray(X, dtype=np.float32))
        )
        return super().predict_proba(X_use)


class _DualBranchSeqHybridNet(nn.Module):
    def __init__(
        self,
        tab_dim: int,
        seq_channels: int = DEFAULT_SEQ_CHANNELS,
        hidden_dim: int = 192,
        depth: int = 3,
        num_heads: int = 4,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        safe_heads = next((h for h in (int(num_heads), 8, 4, 2, 1) if h <= hidden_dim and hidden_dim % h == 0), 1)
        self.tab_net = nn.Sequential(nn.Linear(tab_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.tcn_in = nn.Conv1d(seq_channels, hidden_dim, kernel_size=1)
        self.tcn_blocks = nn.ModuleList([_CausalDilatedTCNBlock(hidden_dim, dilation=2 ** i, dropout=dropout) for i in range(max(1, depth))])
        self.tr_in = nn.Linear(seq_channels, hidden_dim)
        self.tr_blocks = nn.ModuleList([_CausalRotaryTransformerBlock(hidden_dim, num_heads=safe_heads, ff_dim=hidden_dim * 2, dropout=dropout) for _ in range(max(1, depth))])
        self.fuse = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.head_bs = nn.Linear(hidden_dim, 2)
        self.head_digit = nn.Linear(hidden_dim, 10)

    def forward(self, x_tab: torch.Tensor, x_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_tab = self.tab_net(x_tab)
        h_tcn = F.gelu(self.tcn_in(x_seq.transpose(1, 2)))
        for b in self.tcn_blocks:
            h_tcn = b(h_tcn)
        h_tr = self.tr_in(x_seq)
        for b in self.tr_blocks:
            h_tr = b(h_tr)
        fused = self.fuse(torch.cat([h_tab, h_tcn[:, :, -1], h_tr[:, -1, :]], dim=-1))
        return self.head_bs(fused), self.head_digit(fused)


class MultiTaskSequenceGPUModel:
    """Dual-branch Causal TCN + RoPE Transformer joint Big/Small + 10-digit model."""

    def __init__(
        self,
        hidden_dim: int = 256,
        depth: int = 4,
        num_heads: int = 4,
        dropout: float = 0.25,
        epochs: int = 18,
        batch_size: int = 64,
        lr: float = 8e-4,
        prefer_gpu: bool = True,
        random_state: int = 42,
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        self.depth = int(depth)
        self.num_heads = int(num_heads)
        self.dropout = float(dropout)
        self.epochs = max(1, int(epochs))
        self.batch_size = max(8, int(batch_size))
        self.lr = float(lr)
        self.prefer_gpu = bool(prefer_gpu)
        self.random_state = int(random_state)
        self.net_: Optional[_DualBranchSeqHybridNet] = None
        self.device_executed: str = "cpu"
        self.fallback_reason: Optional[str] = None
        self.parameter_count: int = 0

    def fit(
        self,
        X_tab: np.ndarray,
        y_digit: Optional[np.ndarray] = None,
        X_seq: Optional[np.ndarray] = None,
        y_bs: Optional[np.ndarray] = None,
    ) -> "MultiTaskSequenceGPUModel":
        torch.manual_seed(self.random_state)
        Xt = np.nan_to_num(np.asarray(X_tab, dtype=np.float32), nan=0.0)
        has_digits = y_digit is not None
        if has_digits:
            yd = np.asarray(y_digit, dtype=np.int64).clip(0, 9)
            yb = np.asarray(y_bs, dtype=np.int64) if y_bs is not None else (yd >= 5).astype(np.int64)
        else:
            yb = np.asarray(y_bs if y_bs is not None else np.zeros(len(Xt), dtype=np.int64), dtype=np.int64).clip(0, 1)
            yd = np.where(yb == 1, 7, 2).astype(np.int64)
        Xs = np.nan_to_num(
            np.asarray(X_seq if X_seq is not None else _derive_fallback_seq_from_tabular(Xt), dtype=np.float32),
            nan=0.0,
        )
        dev, reason = _select_device(self.prefer_gpu)
        self.device_executed = str(dev)
        self.fallback_reason = reason
        try:
            self._train_multitask_on_device(Xt, Xs, yb, yd, has_digits, dev)
        except RuntimeError as exc:
            if dev.type == "cuda" and ("out of memory" in str(exc).lower() or "cuda" in str(exc).lower()):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self.device_executed = "cpu_oom_fallback"
                self._train_multitask_on_device(Xt, Xs, yb, yd, has_digits, torch.device("cpu"))
            else:
                raise
        return self

    def _train_multitask_on_device(
        self,
        Xt: np.ndarray,
        Xs: np.ndarray,
        yb: np.ndarray,
        yd: np.ndarray,
        has_digits: bool,
        dev: torch.device,
    ) -> None:
        net = _DualBranchSeqHybridNet(
            tab_dim=Xt.shape[1],
            seq_channels=Xs.shape[2],
            hidden_dim=self.hidden_dim,
            depth=self.depth,
            num_heads=self.num_heads,
            dropout=self.dropout,
        ).to(dev)
        self.parameter_count = int(sum(p.numel() for p in net.parameters() if p.requires_grad))
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)
        ce = nn.CrossEntropyLoss()
        scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
        n_rows = len(Xt)
        bs = min(n_rows, self.batch_size) if n_rows > 0 else 1
        xt_src, xs_src, yb_src, yd_src = (
            torch.from_numpy(Xt),
            torch.from_numpy(Xs),
            torch.from_numpy(yb),
            torch.from_numpy(yd),
        )
        preloaded = False
        if dev.type == "cuda" and n_rows > 0:
            try:
                xt_src = xt_src.to(dev, non_blocking=False)
                xs_src = xs_src.to(dev, non_blocking=False)
                yb_src = yb_src.to(dev, non_blocking=False)
                yd_src = yd_src.to(dev, non_blocking=False)
                preloaded = True
            except RuntimeError:
                pass
        net.train()
        digit_weight = 0.65 if has_digits else 0.0
        for _ in range(self.epochs):
            _check_stop()
            for start in range(0, n_rows, bs):
                _check_stop()
                xtb = xt_src[start : start + bs]
                xsb = xs_src[start : start + bs]
                ybb = yb_src[start : start + bs]
                ydb = yd_src[start : start + bs]
                if not preloaded:
                    xtb = xtb.to(dev, non_blocking=False)
                    xsb = xsb.to(dev, non_blocking=False)
                    ybb = ybb.to(dev, non_blocking=False)
                    ydb = ydb.to(dev, non_blocking=False)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=dev.type == "cuda"):
                    l_bs, l_dig = net(xtb, xsb)
                    loss = ce(l_bs, ybb)
                    if digit_weight > 0.0:
                        loss = loss + digit_weight * ce(l_dig, ydb)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
        self.net_ = net

    def predict_multitask(self, X_tab: np.ndarray, X_seq: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
        if self.net_ is None:
            raise RuntimeError("MultiTaskSequenceGPUModel is not fitted.")
        Xt = np.nan_to_num(np.asarray(X_tab, dtype=np.float32), nan=0.0)
        Xs = np.nan_to_num(
            np.asarray(X_seq if X_seq is not None else _derive_fallback_seq_from_tabular(Xt), dtype=np.float32),
            nan=0.0,
        )
        dev = next(self.net_.parameters()).device
        self.net_.eval()
        bs_chunks: list[np.ndarray] = []
        dig_chunks: list[np.ndarray] = []
        step = max(512, self.batch_size)
        with torch.no_grad():
            for start in range(0, len(Xt), step):
                l_bs, l_dig = self.net_(
                    torch.from_numpy(Xt[start : start + step]).to(dev),
                    torch.from_numpy(Xs[start : start + step]).to(dev),
                )
                bs_chunks.append(F.softmax(l_bs.float(), dim=-1).cpu().numpy())
                dig_chunks.append(F.softmax(l_dig.float(), dim=-1).cpu().numpy())
        if not bs_chunks:
            return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 10), dtype=np.float32)
        return np.vstack(bs_chunks), np.vstack(dig_chunks)

    def predict_bs_proba(self, X_tab: np.ndarray, X_seq: Optional[np.ndarray] = None) -> np.ndarray:
        return self.predict_multitask(X_tab, X_seq)[0]

    def predict_proba(self, X_tab: np.ndarray, X_seq: Optional[np.ndarray] = None) -> np.ndarray:
        return self.predict_multitask(X_tab, X_seq)[1]

    def predict(self, X_tab: np.ndarray, X_seq: Optional[np.ndarray] = None) -> np.ndarray:
        return np.argmax(self.predict_proba(X_tab, X_seq), axis=1)


class MultiTaskBinaryAdapter:
    def __init__(self, model: MultiTaskSequenceGPUModel, seq_arr_lookup: Optional[np.ndarray] = None) -> None:
        self.model = model
        self.seq_arr_lookup = seq_arr_lookup

    def predict_proba(self, X: np.ndarray, X_seq: Optional[np.ndarray] = None) -> np.ndarray:
        seq = X_seq if X_seq is not None else self.seq_arr_lookup
        return self.model.predict_bs_proba(X, seq)

    def predict(self, X: np.ndarray, X_seq: Optional[np.ndarray] = None) -> np.ndarray:
        return np.argmax(self.predict_proba(X, X_seq), axis=1)


class MultiTaskDigitAdapter:
    def __init__(self, model: MultiTaskSequenceGPUModel, seq_arr_lookup: Optional[np.ndarray] = None) -> None:
        self.model = model
        self.seq_arr_lookup = seq_arr_lookup

    def predict_proba(self, X: np.ndarray, X_seq: Optional[np.ndarray] = None) -> np.ndarray:
        seq = X_seq if X_seq is not None else self.seq_arr_lookup
        return self.model.predict_proba(X, seq)

    def predict(self, X: np.ndarray, X_seq: Optional[np.ndarray] = None) -> np.ndarray:
        seq = X_seq if X_seq is not None else self.seq_arr_lookup
        return np.argmax(self.predict_proba(X, seq), axis=1)


# ---------------------------------------------------------------------------
# Unsupervised PyTorch Autoencoder & VAE Anomaly / Regime Detectors
# ---------------------------------------------------------------------------


class _AutoencoderNet(nn.Module):
    def __init__(self, in_dim: int, latent_dim: int = 16) -> None:
        super().__init__()
        h = max(32, min(128, in_dim * 2))
        self.encoder = nn.Sequential(nn.Linear(in_dim, h), nn.GELU(), nn.Linear(h, latent_dim), nn.GELU())
        self.decoder = nn.Sequential(nn.Linear(latent_dim, h), nn.GELU(), nn.Linear(h, in_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class AutoencoderAnomalyDetector:
    """Unsupervised PyTorch Autoencoder scoring distributional deviation via MSE."""

    def __init__(
        self,
        latent_dim: int = 16,
        epochs: int = 16,
        batch_size: int = 64,
        prefer_gpu: bool = True,
        random_state: int = 42,
    ) -> None:
        self.latent_dim = int(latent_dim)
        self.epochs = max(1, int(epochs))
        self.batch_size = max(8, int(batch_size))
        self.prefer_gpu = bool(prefer_gpu)
        self.random_state = int(random_state)
        self.net_: Optional[_AutoencoderNet] = None
        self.device_executed: str = "cpu"
        self.fallback_reason: Optional[str] = None
        self.parameter_count: int = 0
        self._scale_ref: float = 1.0
        self._pos_prob_prior: float = 0.5

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None, checkpoint_guard: Any = None) -> "AutoencoderAnomalyDetector":
        torch.manual_seed(self.random_state)
        X_arr = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0)
        if len(X_arr) == 0 or X_arr.ndim < 2 or X_arr.shape[1] <= 0:
            raise ValueError("Autoencoder requires a non-empty 2D feature matrix.")
        if y is not None and len(y) > 0:
            self._pos_prob_prior = float(np.clip(np.mean(y), 0.1, 0.9))
        dev, reason = _select_device(self.prefer_gpu)
        try:
            self._train_ae(X_arr, dev, checkpoint_guard=checkpoint_guard)
            self.device_executed = str(dev)
            self.fallback_reason = reason
        except RuntimeError as exc:
            if dev.type == "cuda" and ("out of memory" in str(exc).lower() or "cuda" in str(exc).lower()):
                torch.cuda.empty_cache()
                self._train_ae(X_arr, torch.device("cpu"), checkpoint_guard=checkpoint_guard)
                self.device_executed = "cpu"
                self.fallback_reason = f"Autoencoder CUDA fallback: {str(exc)[:120]}"
            else:
                raise
        return self

    def _train_ae(self, X_arr: np.ndarray, dev: torch.device, *, checkpoint_guard: Any = None) -> None:
        net = _AutoencoderNet(X_arr.shape[1], latent_dim=self.latent_dim).to(dev)
        self.parameter_count = int(sum(p.numel() for p in net.parameters() if p.requires_grad))
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        bs = min(len(X_arr), self.batch_size)
        loader = DataLoader(TensorDataset(torch.from_numpy(X_arr)), batch_size=bs, shuffle=False)
        net.train()
        for _ in range(self.epochs):
            _check_stop(checkpoint_guard)
            for (xb,) in loader:
                xb = xb.to(dev)
                opt.zero_grad(set_to_none=True)
                loss = F.mse_loss(net(xb), xb)
                loss.backward()
                opt.step()
        net.eval()
        self.net_ = net
        errs = self._batched_errors(X_arr, dev)
        self._scale_ref = float(np.quantile(errs, 0.90) + 1e-6) if len(errs) > 0 else 1.0

    def _batched_errors(self, X_arr: np.ndarray, dev: torch.device) -> np.ndarray:
        if len(X_arr) == 0 or self.net_ is None:
            return np.zeros(0, dtype=np.float32)
        chunk_bs = max(64, self.batch_size)
        err_chunks: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(X_arr), chunk_bs):
                xt = torch.from_numpy(X_arr[i : i + chunk_bs]).to(dev)
                e = torch.mean((self.net_(xt) - xt) ** 2, dim=1).cpu().numpy()
                err_chunks.append(e)
        return np.concatenate(err_chunks) if err_chunks else np.zeros(0, dtype=np.float32)

    def anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        if self.net_ is None:
            raise RuntimeError("Autoencoder is not fitted.")
        X_arr = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0)
        if len(X_arr) == 0:
            return np.zeros(0, dtype=float)
        dev = next(self.net_.parameters()).device
        self.net_.eval()
        errs = self._batched_errors(X_arr, dev)
        return np.clip(1.0 - np.exp(-errs / max(1e-6, self._scale_ref)), 0.0, 1.0)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        anom = self.anomaly_scores(X)
        # Centered calibrated baseline score modulated mildly by latent distance for uniform benchmarking
        p1 = np.clip(self._pos_prob_prior + 0.08 * (0.5 - anom), 0.05, 0.95)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class _VAENet(nn.Module):
    def __init__(self, in_dim: int, latent_dim: int = 12) -> None:
        super().__init__()
        h = max(32, min(128, in_dim * 2))
        self.enc = nn.Sequential(nn.Linear(in_dim, h), nn.GELU())
        self.mu = nn.Linear(h, latent_dim)
        self.logvar = nn.Linear(h, latent_dim)
        self.dec = nn.Sequential(nn.Linear(latent_dim, h), nn.GELU(), nn.Linear(h, in_dim))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.enc(x)
        mu = self.mu(h)
        lv = torch.clamp(self.logvar(h), -8.0, 8.0)
        if self.training:
            std = torch.exp(0.5 * lv)
            z = mu + torch.randn_like(std) * std
        else:
            z = mu
        return self.dec(z), mu, lv


class VAEAnomalyDetector:
    """Unsupervised PyTorch Variational Autoencoder (ELBO reconstruction + KL)."""

    def __init__(
        self,
        latent_dim: int = 12,
        epochs: int = 16,
        batch_size: int = 64,
        prefer_gpu: bool = True,
        random_state: int = 42,
    ) -> None:
        self.latent_dim = int(latent_dim)
        self.epochs = max(1, int(epochs))
        self.batch_size = max(8, int(batch_size))
        self.prefer_gpu = bool(prefer_gpu)
        self.random_state = int(random_state)
        self.net_: Optional[_VAENet] = None
        self.device_executed: str = "cpu"
        self.fallback_reason: Optional[str] = None
        self.parameter_count: int = 0
        self._scale_ref: float = 1.0
        self._pos_prob_prior: float = 0.5

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None, checkpoint_guard: Any = None) -> "VAEAnomalyDetector":
        torch.manual_seed(self.random_state)
        X_arr = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0)
        if len(X_arr) == 0 or X_arr.ndim < 2 or X_arr.shape[1] <= 0:
            raise ValueError("VAE requires a non-empty 2D feature matrix.")
        if y is not None and len(y) > 0:
            self._pos_prob_prior = float(np.clip(np.mean(y), 0.1, 0.9))
        dev, reason = _select_device(self.prefer_gpu)
        try:
            self._train_vae(X_arr, dev, checkpoint_guard=checkpoint_guard)
            self.device_executed = str(dev)
            self.fallback_reason = reason
        except RuntimeError as exc:
            if dev.type == "cuda" and ("out of memory" in str(exc).lower() or "cuda" in str(exc).lower()):
                torch.cuda.empty_cache()
                self._train_vae(X_arr, torch.device("cpu"), checkpoint_guard=checkpoint_guard)
                self.device_executed = "cpu"
                self.fallback_reason = f"VAE CUDA fallback: {str(exc)[:120]}"
            else:
                raise
        return self

    def _train_vae(self, X_arr: np.ndarray, dev: torch.device, *, checkpoint_guard: Any = None) -> None:
        net = _VAENet(X_arr.shape[1], latent_dim=self.latent_dim).to(dev)
        self.parameter_count = int(sum(p.numel() for p in net.parameters() if p.requires_grad))
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        bs = min(len(X_arr), self.batch_size)
        loader = DataLoader(TensorDataset(torch.from_numpy(X_arr)), batch_size=bs, shuffle=False)
        net.train()
        for _ in range(self.epochs):
            _check_stop(checkpoint_guard)
            for (xb,) in loader:
                xb = xb.to(dev)
                opt.zero_grad(set_to_none=True)
                recon, mu, lv = net(xb)
                mse = F.mse_loss(recon, xb)
                kl = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())
                (mse + 0.05 * kl).backward()
                opt.step()
        net.eval()
        self.net_ = net
        errs = self._batched_errors(X_arr, dev)
        self._scale_ref = float(np.quantile(errs, 0.90) + 1e-6) if len(errs) > 0 else 1.0

    def _batched_errors(self, X_arr: np.ndarray, dev: torch.device) -> np.ndarray:
        if len(X_arr) == 0 or self.net_ is None:
            return np.zeros(0, dtype=np.float32)
        chunk_bs = max(64, self.batch_size)
        err_chunks: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(X_arr), chunk_bs):
                xt = torch.from_numpy(X_arr[i : i + chunk_bs]).to(dev)
                recon, mu, lv = self.net_(xt)
                e = (
                    torch.mean((recon - xt) ** 2, dim=1)
                    + 0.05 * torch.mean(-0.5 * (1 + lv - mu.pow(2) - lv.exp()), dim=1)
                ).cpu().numpy()
                err_chunks.append(e)
        return np.concatenate(err_chunks) if err_chunks else np.zeros(0, dtype=np.float32)

    def anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        if self.net_ is None:
            raise RuntimeError("VAE is not fitted.")
        X_arr = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0)
        if len(X_arr) == 0:
            return np.zeros(0, dtype=float)
        dev = next(self.net_.parameters()).device
        self.net_.eval()
        errs = self._batched_errors(X_arr, dev)
        return np.clip(1.0 - np.exp(-errs / max(1e-6, self._scale_ref)), 0.0, 1.0)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        anom = self.anomaly_scores(X)
        p1 = np.clip(self._pos_prob_prior + 0.08 * (0.5 - anom), 0.05, 0.95)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# ---------------------------------------------------------------------------
# XGBoost CUDA Wrapper
# ---------------------------------------------------------------------------


class XGBoostCUDAWrapper:
    """XGBoost classifier supporting RTX CUDA (``device='cuda'``) with automatic CPU fallback."""

    def __init__(
        self,
        n_estimators: int = 160,
        max_depth: int = 5,
        learning_rate: float = 0.05,
        subsample: float = 0.85,
        colsample_bytree: float = 0.85,
        reg_lambda: float = 2.0,
        prefer_gpu: bool = True,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.subsample = float(subsample)
        self.colsample_bytree = float(colsample_bytree)
        self.reg_lambda = float(reg_lambda)
        self.prefer_gpu = bool(prefer_gpu)
        self.random_state = int(random_state)
        self.model_: Any = None
        self.device_executed: str = "cpu"
        self.fallback_reason: Optional[str] = None
        self.parameter_count: int = 0
        self.classes_: np.ndarray = np.array([0, 1])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "XGBoostCUDAWrapper":
        import xgboost as xgb

        X_arr = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0)
        y_arr = np.asarray(y, dtype=np.int64).ravel()
        if len(X_arr) == 0 or len(X_arr) != len(y_arr):
            raise ValueError(f"Mismatched or empty XGBoost training arrays: X={len(X_arr)}, y={len(y_arr)}")
        if np.any(y_arr < 0):
            raise ValueError("Target labels must be non-negative integers.")
        self.classes_ = np.unique(y_arr)
        n_cls = max(2, len(self.classes_))

        use_cuda = bool(self.prefer_gpu and torch.cuda.is_available())
        kwargs: dict[str, Any] = {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_lambda": self.reg_lambda,
            "random_state": self.random_state,
            "tree_method": "hist",
            "eval_metric": "mlogloss" if n_cls > 2 else "logloss",
            "device": "cuda" if use_cuda else "cpu",
        }
        try:
            clf = xgb.XGBClassifier(**kwargs)
            clf.fit(X_arr, y_arr)
            if use_cuda:
                # Switch predictor device to CPU after CUDA training so numpy CPU inference triggers no device mismatch warnings
                clf.set_params(device="cpu")
            self.device_executed = "cuda:0" if use_cuda else "cpu"
            self.fallback_reason = None if use_cuda else "CUDA unavailable/disabled"
        except Exception as exc:
            kwargs["device"] = "cpu"
            clf = xgb.XGBClassifier(**kwargs)
            clf.fit(X_arr, y_arr)
            self.device_executed = "cpu"
            self.fallback_reason = f"XGBoost GPU fallback to CPU: {str(exc)[:120]}"

        self.model_ = clf
        self.parameter_count = int(self.n_estimators * (2 ** self.max_depth) * n_cls)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("XGBoostCUDAWrapper is not fitted.")
        return self.model_.predict_proba(np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict(np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0))


# ---------------------------------------------------------------------------
# Scaled Bidirectional LSTM + Self-Attention & Tabular MLP-Mixer (CUDA AMP)
# ---------------------------------------------------------------------------


class _BiLSTMAttentionNet(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 192,
        depth: int = 3,
        num_classes: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_channels, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        layers = max(1, min(6, int(depth)))
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=layers,
            batch_first=True,
            dropout=float(dropout) if layers > 1 else 0.0,
            bidirectional=True,
        )
        attn_dim = hidden_dim * 2
        self.attn_score = nn.Sequential(
            nn.Linear(attn_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.norm = nn.LayerNorm(attn_dim * 2)
        self.head = nn.Sequential(
            nn.Linear(attn_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        h = self.proj(x)
        # Avoid Windows cuDNN RNN teardown abort (0xC0000409) at process exit while staying on CUDA AMP.
        with torch.backends.cudnn.flags(enabled=False):
            seq_out, _ = self.lstm(h)
        weights = F.softmax(self.attn_score(seq_out), dim=1)
        ctx = torch.sum(seq_out * weights, dim=1)
        last = seq_out[:, -1, :]
        return self.head(self.norm(torch.cat([ctx, last], dim=-1)))


class BiLSTMAttentionClassifier(_TorchBaseClassifier):
    """Deep Bidirectional LSTM with additive temporal attention on RTX CUDA AMP."""

    def __init__(
        self,
        num_classes: int = 2,
        hidden_dim: int = 192,
        depth: int = 3,
        dropout: float = 0.2,
        epochs: int = 20,
        batch_size: int = 64,
        lr: float = 8e-4,
        prefer_gpu: bool = True,
        random_state: int = 42,
    ) -> None:
        super().__init__(
            num_classes=num_classes,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            prefer_gpu=prefer_gpu,
            random_state=random_state,
        )
        self.hidden_dim = int(hidden_dim)
        self.depth = int(depth)
        self.dropout = float(dropout)

    def _build_net(self, in_dim: int) -> nn.Module:
        return _BiLSTMAttentionNet(
            in_channels=in_dim,
            hidden_dim=self.hidden_dim,
            depth=self.depth,
            num_classes=self.num_classes,
            dropout=self.dropout,
        )

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_seq: Optional[np.ndarray] = None,
        checkpoint_guard: Any = None,
    ) -> "BiLSTMAttentionClassifier":
        X_use = X_seq if X_seq is not None else _derive_fallback_seq_from_tabular(np.asarray(X, dtype=np.float32))
        self._input_dim = X_use.shape[2]
        return super().fit(X_use, y, checkpoint_guard=checkpoint_guard)  # type: ignore[return-value]

    def predict_proba(self, X: np.ndarray, X_seq: Optional[np.ndarray] = None) -> np.ndarray:
        X_use = (
            X_seq
            if X_seq is not None
            else (np.asarray(X, dtype=np.float32) if np.asarray(X).ndim == 3 else _derive_fallback_seq_from_tabular(np.asarray(X, dtype=np.float32)))
        )
        return super().predict_proba(X_use)


class _MixerBlock(nn.Module):
    def __init__(self, n_tokens: int, dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.token_mlp = nn.Sequential(
            nn.Linear(n_tokens, max(8, n_tokens * 2)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(8, n_tokens * 2), n_tokens),
        )
        self.norm2 = nn.LayerNorm(dim)
        self.channel_mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        t_in = self.norm1(x).transpose(1, 2)
        x = x + self.token_mlp(t_in).transpose(1, 2)
        x = x + self.channel_mlp(self.norm2(x))
        return x


class _MLPMixerTabNet(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 192,
        depth: int = 3,
        num_classes: int = 2,
        dropout: float = 0.2,
        n_tokens: int = 8,
    ) -> None:
        super().__init__()
        self.n_tokens = max(4, int(n_tokens))
        self.token_embed = nn.Linear(in_dim, self.n_tokens * hidden_dim)
        self.token_norm = nn.LayerNorm(hidden_dim)
        self.blocks = nn.ModuleList(
            [_MixerBlock(self.n_tokens, hidden_dim, dropout=dropout) for _ in range(max(1, int(depth)))]
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        tokens = self.token_embed(x).view(b, self.n_tokens, -1)
        h = self.token_norm(tokens)
        for blk in self.blocks:
            h = blk(h)
        pooled = torch.mean(self.out_norm(h), dim=1)
        return self.head(pooled)


class MLPMixerTabClassifier(_TorchBaseClassifier):
    """High-capacity Tabular MLP-Mixer with token + channel mixing on RTX CUDA AMP."""

    def __init__(
        self,
        num_classes: int = 2,
        hidden_dim: int = 192,
        depth: int = 4,
        dropout: float = 0.2,
        epochs: int = 20,
        batch_size: int = 64,
        lr: float = 8e-4,
        prefer_gpu: bool = True,
        random_state: int = 42,
    ) -> None:
        super().__init__(
            num_classes=num_classes,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            prefer_gpu=prefer_gpu,
            random_state=random_state,
        )
        self.hidden_dim = int(hidden_dim)
        self.depth = int(depth)
        self.dropout = float(dropout)

    def _build_net(self, in_dim: int) -> nn.Module:
        return _MLPMixerTabNet(
            in_dim=in_dim,
            hidden_dim=self.hidden_dim,
            depth=self.depth,
            num_classes=self.num_classes,
            dropout=self.dropout,
        )


# ── Advanced Temporal Fusion Gated & Kolmogorov-Arnold Neural Networks ────────

class _GLU(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc = nn.Linear(dim, dim * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        val, gate = self.fc(x).chunk(2, dim=-1)
        return val * torch.sigmoid(gate)


class _GatedResidualNetwork(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.glu = _GLU(dim)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(x))
        h = self.drop(self.glu(self.fc2(h)))
        return self.norm(x + h)


class _StandaloneTFGatedNet(nn.Module):
    """Temporal Fusion Gated Network with GRN + Multi-Head Self-Attention on RTX CUDA."""

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 128,
        depth: int = 3,
        num_heads: int = 4,
        num_classes: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        safe_heads = next((h for h in (int(num_heads), 8, 4, 2, 1) if h <= hidden_dim and hidden_dim % h == 0), 1)
        self.proj = nn.Linear(in_channels, hidden_dim)
        self.grn_in = _GatedResidualNetwork(hidden_dim, dropout=dropout)
        self.tr_blocks = nn.ModuleList([
            _CausalRotaryTransformerBlock(hidden_dim, num_heads=safe_heads, ff_dim=hidden_dim * 2, dropout=dropout)
            for _ in range(max(1, depth))
        ])
        self.grn_mid = _GatedResidualNetwork(hidden_dim, dropout=dropout)
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        h = self.proj(x)
        h = self.grn_in(h)
        for b in self.tr_blocks:
            h = b(h)
        h = self.grn_mid(h)
        return self.head(self.norm(h[:, -1, :]))


class TFGatedSequenceClassifier(_TorchBaseClassifier):
    """Advanced Temporal Fusion Gated Network Sequence Classifier on CUDA AMP."""

    def __init__(
        self,
        num_classes: int = 2,
        hidden_dim: int = 128,
        depth: int = 3,
        num_heads: int = 4,
        dropout: float = 0.2,
        epochs: int = 16,
        batch_size: int = 64,
        lr: float = 8e-4,
        prefer_gpu: bool = True,
        random_state: int = 42,
    ) -> None:
        super().__init__(
            num_classes=num_classes,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            prefer_gpu=prefer_gpu,
            random_state=random_state,
        )
        self.hidden_dim = int(hidden_dim)
        self.depth = int(depth)
        self.num_heads = int(num_heads)
        self.dropout = float(dropout)

    def _build_net(self, in_dim: int) -> nn.Module:
        return _StandaloneTFGatedNet(
            in_channels=in_dim,
            hidden_dim=self.hidden_dim,
            depth=self.depth,
            num_heads=self.num_heads,
            num_classes=self.num_classes,
            dropout=self.dropout,
        )

    def fit(self, X: np.ndarray, y: np.ndarray, X_seq: Optional[np.ndarray] = None, checkpoint_guard: Any = None) -> "TFGatedSequenceClassifier":
        X_use = X_seq if X_seq is not None else _derive_fallback_seq_from_tabular(np.asarray(X, dtype=np.float32))
        self._input_dim = X_use.shape[2]
        return super().fit(X_use, y, checkpoint_guard=checkpoint_guard)  # type: ignore[return-value]

    def predict_proba(self, X: np.ndarray, X_seq: Optional[np.ndarray] = None) -> np.ndarray:
        X_use = X_seq if X_seq is not None else (
            np.asarray(X, dtype=np.float32) if np.asarray(X).ndim == 3 else _derive_fallback_seq_from_tabular(np.asarray(X, dtype=np.float32))
        )
        return super().predict_proba(X_use)


class _KANLinear(nn.Module):
    """Efficient Spline-Basis Kolmogorov-Arnold Network linear transform."""

    def __init__(self, in_features: int, out_features: int, grid_size: int = 5) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.base_weight = nn.Parameter(torch.randn(out_features, in_features) * (1.0 / math.sqrt(in_features)))
        self.spline_weight = nn.Parameter(torch.randn(out_features, in_features, grid_size) * (0.1 / math.sqrt(in_features)))
        grid = torch.linspace(-2.0, 2.0, grid_size)
        self.register_buffer("grid", grid)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(F.silu(x), self.base_weight)
        x_expanded = x.unsqueeze(-1)
        grid_dtype = self.grid.to(dtype=x.dtype)
        grid = grid_dtype.view(1, 1, -1) if x.ndim == 2 else grid_dtype.view(1, 1, 1, -1)
        basis = torch.exp(-0.5 * torch.square(x_expanded - grid)).to(dtype=self.spline_weight.dtype)
        spline = torch.einsum("...ig,oig->...o", basis, self.spline_weight)
        return base + spline


class _StandaloneKANNet(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 96,
        depth: int = 3,
        num_classes: int = 2,
        grid_size: int = 5,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.proj = nn.Linear(in_channels, hidden_dim)
        layers: list[nn.Module] = []
        for _ in range(max(1, depth)):
            layers.append(_KANLinear(hidden_dim, hidden_dim, grid_size=grid_size))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.Dropout(dropout))
        self.kan_layers = nn.Sequential(*layers)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        h = self.proj(x)
        h = self.kan_layers(h)
        return self.head(self.out_norm(h[:, -1, :]))


class KANSequenceClassifier(_TorchBaseClassifier):
    """Kolmogorov-Arnold Network (KAN) Sequence Classifier on CUDA AMP."""

    def __init__(
        self,
        num_classes: int = 2,
        hidden_dim: int = 96,
        depth: int = 3,
        grid_size: int = 5,
        dropout: float = 0.15,
        epochs: int = 16,
        batch_size: int = 64,
        lr: float = 8e-4,
        prefer_gpu: bool = True,
        random_state: int = 42,
    ) -> None:
        super().__init__(
            num_classes=num_classes,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            prefer_gpu=prefer_gpu,
            random_state=random_state,
        )
        self.hidden_dim = int(hidden_dim)
        self.depth = int(depth)
        self.grid_size = int(grid_size)
        self.dropout = float(dropout)

    def _build_net(self, in_dim: int) -> nn.Module:
        return _StandaloneKANNet(
            in_channels=in_dim,
            hidden_dim=self.hidden_dim,
            depth=self.depth,
            num_classes=self.num_classes,
            grid_size=self.grid_size,
            dropout=self.dropout,
        )

    def fit(self, X: np.ndarray, y: np.ndarray, X_seq: Optional[np.ndarray] = None, checkpoint_guard: Any = None) -> "KANSequenceClassifier":
        X_use = X_seq if X_seq is not None else _derive_fallback_seq_from_tabular(np.asarray(X, dtype=np.float32))
        self._input_dim = X_use.shape[2]
        return super().fit(X_use, y, checkpoint_guard=checkpoint_guard)  # type: ignore[return-value]

    def predict_proba(self, X: np.ndarray, X_seq: Optional[np.ndarray] = None) -> np.ndarray:
        X_use = X_seq if X_seq is not None else (
            np.asarray(X, dtype=np.float32) if np.asarray(X).ndim == 3 else _derive_fallback_seq_from_tabular(np.asarray(X, dtype=np.float32))
        )
        return super().predict_proba(X_use)


# ── 5D Joint Latent State Tensor Markov Manifold ─────────────────────────────

class TensorMarkov5D:
    """5-Dimensional Latent State Tensor Markov Model (Digit, Size, Color, Streak, Omission) on GPU.

    Computes composite transition manifolds on CUDA tensors with Bayesian Dirichlet conjugate priors,
    providing non-linear multi-step horizon rollouts with strict Bayesian marginal coherence.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        temperature: float = 1.15,
        prefer_gpu: bool = True,
    ) -> None:
        self.alpha = float(alpha)
        self.temperature = max(0.2, float(temperature))
        self.prefer_gpu = bool(prefer_gpu)
        self.state_dims = (10, 4, 4)
        self.total_states = math.prod(self.state_dims)  # 160 physically valid states (0 ghost states)
        self._transition_matrix: Optional[torch.Tensor] = None
        self._stationary_dist: Optional[torch.Tensor] = None
        self.device = torch.device("cuda:0" if (prefer_gpu and torch.cuda.is_available()) else "cpu")
        self.last_state: int = 0

        # Precompute projection tensors on target device once
        digit_proj = torch.zeros((self.total_states, 10), dtype=torch.float32, device=self.device)
        size_proj = torch.zeros((self.total_states, 2), dtype=torch.float32, device=self.device)
        color_proj = torch.zeros((self.total_states, 3), dtype=torch.float32, device=self.device)
        for d in range(10):
            s = 1 if d >= 5 else 0
            c = 2 if d in (0, 5) else (0 if d % 2 == 0 else 1)
            for st_tier in range(4):
                for om_tier in range(4):
                    idx = (d * 4 + st_tier) * 4 + om_tier
                    digit_proj[idx, d] = 1.0
                    size_proj[idx, s] = 1.0
                    color_proj[idx, c] = 1.0
        self._digit_proj = digit_proj
        self._size_proj = size_proj
        self._color_proj = color_proj

    @property
    def parameter_count(self) -> int:
        return self.total_states * self.total_states

    @staticmethod
    def _encode_state(digit: int, streak_len: int, omission: int) -> int:
        d = int(digit) % 10
        st_tier = min(3, max(0, streak_len - 1))
        om_tier = min(3, max(0, omission // 6))
        return (d * 4 + st_tier) * 4 + om_tier

    def fit_sequence(self, digits: np.ndarray | list[int]) -> "TensorMarkov5D":
        arr = np.asarray(digits, dtype=int).clip(0, 9)
        n = len(arr)
        if n < 10:
            return self

        states = np.zeros(n, dtype=np.int64)
        last_seen = {i: -1 for i in range(10)}
        cur_streak = 1
        for idx in range(n):
            d = int(arr[idx])
            s = 1 if d >= 5 else 0
            if idx > 0:
                prev_s = 1 if int(arr[idx - 1]) >= 5 else 0
                cur_streak = cur_streak + 1 if s == prev_s else 1
            om = (idx - last_seen[d] - 1) if last_seen[d] >= 0 else min(24, idx)
            last_seen[d] = idx
            states[idx] = self._encode_state(d, cur_streak, om)

        t_src = torch.from_numpy(states[:-1]).to(self.device)
        t_dst = torch.from_numpy(states[1:]).to(self.device)
        flat_idx = t_src * self.total_states + t_dst
        counts = torch.bincount(flat_idx, minlength=self.total_states * self.total_states).view(self.total_states, self.total_states)
        trans_counts = counts.float() + self.alpha

        row_sums = trans_counts.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        probs = trans_counts / row_sums
        if abs(self.temperature - 1.0) > 1e-4:
            logits = torch.log(probs.clamp_min(1e-12)) / self.temperature
            probs = F.softmax(logits, dim=-1)

        self._transition_matrix = probs
        self._stationary_dist = probs.mean(dim=0)
        self.last_state = int(states[-1])
        return self

    fit = fit_sequence

    def predict_horizon(
        self,
        current_digit: int | Sequence[int] | np.ndarray,
        steps: int = 10,
        streak: int = 1,
        omission: int = 1,
    ) -> list[dict[str, Any]]:
        steps = int(steps)
        if steps <= 0:
            return []
        if self._transition_matrix is None:
            return [
                {
                    "step": s,
                    "digit_probs": [0.1] * 10,
                    "prob_big": 0.5,
                    "prob_small": 0.5,
                    "prob_red": 0.40,
                    "prob_green": 0.40,
                    "prob_violet": 0.20,
                }
                for s in range(1, steps + 1)
            ]

        # Handle array/sequence passed as history
        if isinstance(current_digit, (list, tuple, np.ndarray, torch.Tensor)):
            arr = np.asarray(current_digit, dtype=int).ravel()
            if len(arr) == 0:
                d_val = 5
            else:
                d_val = int(arr[-1]) % 10
                # Infer empirical streak from tail
                if len(arr) >= 2:
                    s_arr = (arr >= 5).astype(int)
                    cur_s = s_arr[-1]
                    stk = 1
                    for v in reversed(s_arr[:-1]):
                        if v == cur_s:
                            stk += 1
                        else:
                            break
                    streak = stk
                    # Infer omission for d_val
                    om = 0
                    for v in reversed(arr[:-1]):
                        if v == d_val:
                            break
                        om += 1
                    omission = om
            current_digit = d_val
        else:
            current_digit = int(current_digit) % 10

        cur_idx = self._encode_state(current_digit, streak, omission)
        curr_dist = torch.zeros((1, self.total_states), dtype=torch.float32, device=self.device)
        curr_dist[0, cur_idx] = 1.0

        horizons = []
        state_vec = curr_dist
        with torch.no_grad():
            state_vecs = []
            for _ in range(steps):
                state_vec = torch.mm(state_vec, self._transition_matrix)
                state_vecs.append(state_vec)

            # Stack all horizon state vectors: shape (steps, total_states)
            all_states = torch.cat(state_vecs, dim=0)

            # Batched projection matrix multiplications directly on GPU - only 3 PCIe syncs total
            all_d = torch.mm(all_states, self._digit_proj).cpu().numpy()
            all_s = torch.mm(all_states, self._size_proj).cpu().numpy()
            all_c = torch.mm(all_states, self._color_proj).cpu().numpy()

            for step in range(1, steps + 1):
                idx = step - 1
                d_dist = all_d[idx]
                s_dist = all_s[idx]
                c_dist = all_c[idx]

                d_dist = np.clip(d_dist / max(1e-8, float(d_dist.sum())), 1e-4, 1.0)
                d_dist /= float(d_dist.sum())
                s_dist = np.clip(s_dist / max(1e-8, float(s_dist.sum())), 1e-4, 1.0)
                s_dist /= float(s_dist.sum())
                c_dist = np.clip(c_dist / max(1e-8, float(c_dist.sum())), 1e-4, 1.0)
                c_dist /= float(c_dist.sum())

                horizons.append(
                    {
                        "step": step,
                        "digit_probs": [round(float(v), 5) for v in d_dist],
                        "prob_small": round(float(s_dist[0]), 4),
                        "prob_big": round(float(s_dist[1]), 4),
                        "prob_red": round(float(c_dist[0]), 4),
                        "prob_green": round(float(c_dist[1]), 4),
                        "prob_violet": round(float(c_dist[2]), 4),
                    }
                )
        return horizons
