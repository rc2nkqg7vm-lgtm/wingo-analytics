"""Lightweight thread-safe telemetry, latency quantile, NVML GPU, and Prometheus monitor."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import threading
import time
from typing import Any, Optional
import uuid

try:
    import psutil
except ImportError:
    psutil = None  # type: ignore[assignment]


_LOCK = threading.RLock()
_NVML_LOCK = threading.Lock()
_BOOT_TIME_MONO = time.monotonic()
_ERROR_HISTORY: deque[dict[str, Any]] = deque(maxlen=100)
_INFERENCE_HISTORY: deque[dict[str, Any]] = deque(maxlen=200)
_LATENCY_BUCKETS: dict[str, deque[float]] = {
    "ingestion": deque(maxlen=500),
    "normalization": deque(maxlen=500),
    "persistence": deque(maxlen=500),
    "analysis": deque(maxlen=500),
    "api_request": deque(maxlen=500),
}
_COUNTERS: dict[str, int] = {
    "ingestion_success_total": 0,
    "ingestion_error_total": 0,
    "inference_runs_total": 0,
    "failover_events_total": 0,
    "backup_runs_total": 0,
    "auth_denied_total": 0,
}


def reset_system_monitor() -> None:
    global _BOOT_TIME_MONO
    with _LOCK:
        _BOOT_TIME_MONO = time.monotonic()
        _ERROR_HISTORY.clear()
        _INFERENCE_HISTORY.clear()
        for q in _LATENCY_BUCKETS.values():
            q.clear()
        for k in list(_COUNTERS):
            _COUNTERS[k] = 0


def new_correlation_id() -> str:
    return uuid.uuid4().hex[:12]


def inc_counter(name: str, delta: int = 1) -> None:
    with _LOCK:
        _COUNTERS[name] = _COUNTERS.get(name, 0) + int(delta)


def record_latency(bucket: str, latency_ms: float) -> None:
    with _LOCK:
        if bucket not in _LATENCY_BUCKETS:
            _LATENCY_BUCKETS[bucket] = deque(maxlen=500)
        _LATENCY_BUCKETS[bucket].append(max(0.0, float(latency_ms)))


def record_error_event(component: str, message: str, *, correlation_id: Optional[str] = None) -> None:
    with _LOCK:
        _COUNTERS["ingestion_error_total"] += 1
        _ERROR_HISTORY.append(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "component": str(component),
                "message": str(message)[:500],
                "correlation_id": correlation_id or new_correlation_id(),
            }
        )


def record_inference_event(
    *,
    stage: str = "evaluation",
    model_count: int = 1,
    latency_ms: float = 0.0,
    gpu_used: bool = False,
    device: str = "cpu",
    scale_tier: str = "standard",
    total_params: int = 0,
    correlation_id: Optional[str] = None,
) -> None:
    with _LOCK:
        _COUNTERS["inference_runs_total"] += 1
        record_latency("analysis", latency_ms)
        _INFERENCE_HISTORY.append(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "stage": stage,
                "model_count": int(model_count),
                "latency_ms": round(float(latency_ms), 2),
                "gpu_used": bool(gpu_used),
                "device": str(device),
                "scale_tier": str(scale_tier),
                "total_params": int(total_params),
                "correlation_id": correlation_id or new_correlation_id(),
            }
        )


def _quantiles(vals: deque[float]) -> dict[str, float]:
    if not vals:
        return {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0}
    arr = sorted(vals)
    n = len(arr)

    def _pct(p: float) -> float:
        idx = min(n - 1, max(0, int(round((n - 1) * p))))
        return round(arr[idx], 3)

    return {
        "count": n,
        "p50_ms": _pct(0.50),
        "p95_ms": _pct(0.95),
        "p99_ms": _pct(0.99),
        "max_ms": round(arr[-1], 3),
    }


def _collect_nvml_gpu_metrics() -> dict[str, Any]:
    """Read real GPU metrics via NVML without importing heavy torch unnecessarily."""
    with _NVML_LOCK:
        try:
            import pynvml

            pynvml.nvmlInit()
            try:
                count = int(pynvml.nvmlDeviceGetCount())
                if count <= 0:
                    return {"available": False, "device_count": 0}
                h = pynvml.nvmlDeviceGetHandleByIndex(0)
                name = pynvml.nvmlDeviceGetName(h)
                if isinstance(name, bytes):
                    name = name.decode("utf-8", errors="replace")
                mem = pynvml.nvmlDeviceGetMemoryInfo(h)
                util = pynvml.nvmlDeviceGetUtilizationRates(h)
                try:
                    temp_c = int(pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU))
                except Exception:
                    temp_c = None
                return {
                    "available": True,
                    "device_count": count,
                    "gpu_name": str(name),
                    "vram_total_mb": round(mem.total / (1024 * 1024), 1),
                    "vram_used_mb": round(mem.used / (1024 * 1024), 1),
                    "vram_free_mb": round(mem.free / (1024 * 1024), 1),
                    "vram_used_pct": round(100.0 * mem.used / max(1, mem.total), 2),
                    "gpu_util_pct": float(util.gpu),
                    "mem_util_pct": float(util.memory),
                    "temperature_c": temp_c,
                }
            finally:
                try:
                    pynvml.nvmlShutdown()
                except Exception:
                    pass
        except Exception as exc:
            return {"available": False, "device_count": 0, "error": str(exc)}


def _collect_resource_metrics() -> dict[str, Any]:
    import sys

    metrics: dict[str, Any] = {
        "cpu_percent": 0.0,
        "ram_used_mb": 0.0,
        "ram_total_mb": 0.0,
        "ram_percent": 0.0,
        "process_rss_mb": 0.0,
        "gpu_loaded_in_process": "torch" in sys.modules,
        "gpu_cuda_available": False,
        "gpu_name": None,
        "nvml": _collect_nvml_gpu_metrics(),
    }
    if metrics["nvml"].get("available"):
        metrics["gpu_cuda_available"] = True
        metrics["gpu_name"] = metrics["nvml"].get("gpu_name")

    if psutil is not None:
        try:
            proc = psutil.Process()
            vm = psutil.virtual_memory()
            metrics["cpu_percent"] = float(psutil.cpu_percent(interval=None))
            metrics["ram_used_mb"] = round(vm.used / (1024 * 1024), 1)
            metrics["ram_total_mb"] = round(vm.total / (1024 * 1024), 1)
            metrics["ram_percent"] = float(vm.percent)
            metrics["process_rss_mb"] = round(proc.memory_info().rss / (1024 * 1024), 1)
        except Exception:
            pass

    if "torch" in sys.modules:
        try:
            torch = sys.modules["torch"]
            if getattr(torch, "cuda", None) and torch.cuda.is_available():
                metrics["gpu_cuda_available"] = True
                metrics["gpu_name"] = str(torch.cuda.get_device_name(0))
                metrics["torch_allocated_mb"] = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 2)
                metrics["torch_reserved_mb"] = round(torch.cuda.memory_reserved(0) / (1024 * 1024), 2)
        except Exception:
            pass
    return metrics


def get_system_snapshot() -> dict[str, Any]:
    with _LOCK:
        latencies = {k: _quantiles(q) for k, q in _LATENCY_BUCKETS.items()}
        errors = list(_ERROR_HISTORY)
        inferences = list(_INFERENCE_HISTORY)
        counters = dict(_COUNTERS)

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "uptime_seconds": round(time.monotonic() - _BOOT_TIME_MONO, 2),
        "resources": _collect_resource_metrics(),
        "latencies": latencies,
        "counters": counters,
        "recent_errors": errors[-20:],
        "recent_inferences": inferences[-20:],
        "error_count": len(errors),
        "inference_count": len(inferences),
    }


def render_prometheus_metrics() -> str:
    """Export real runtime counters, latencies, RAM, and NVML GPU gauges in Prometheus text format."""
    snap = get_system_snapshot()
    res = snap["resources"]
    nv = res.get("nvml", {})
    lines = [
        "# HELP wingo_uptime_seconds Process uptime in seconds",
        "# TYPE wingo_uptime_seconds gauge",
        f"wingo_uptime_seconds {snap['uptime_seconds']}",
        "# HELP wingo_process_rss_bytes Resident set size of Python process",
        "# TYPE wingo_process_rss_bytes gauge",
        f"wingo_process_rss_bytes {int(res.get('process_rss_mb', 0.0) * 1024 * 1024)}",
        "# HELP wingo_cpu_percent System CPU utilization percentage",
        "# TYPE wingo_cpu_percent gauge",
        f"wingo_cpu_percent {res.get('cpu_percent', 0.0)}",
        "# HELP wingo_gpu_available Whether an NVIDIA CUDA GPU is accessible via NVML/PyTorch",
        "# TYPE wingo_gpu_available gauge",
        f"wingo_gpu_available {1 if res.get('gpu_cuda_available') else 0}",
    ]
    if nv.get("available"):
        lines.extend(
            [
                f"wingo_gpu_vram_used_mb {nv.get('vram_used_mb', 0.0)}",
                f"wingo_gpu_vram_total_mb {nv.get('vram_total_mb', 0.0)}",
                f"wingo_gpu_util_percent {nv.get('gpu_util_pct', 0.0)}",
            ]
        )
        if nv.get("temperature_c") is not None:
            lines.append(f"wingo_gpu_temperature_celsius {nv['temperature_c']}")
    for k, v in snap["counters"].items():
        lines.append(f"# TYPE wingo_{k} counter")
        lines.append(f"wingo_{k} {int(v)}")
    for bucket, stats in snap["latencies"].items():
        lines.append(f'wingo_latency_p50_ms{{stage="{bucket}"}} {stats["p50_ms"]}')
        lines.append(f'wingo_latency_p95_ms{{stage="{bucket}"}} {stats["p95_ms"]}')
    return "\n".join(lines) + "\n"
