"""Unified FastAPI Service for WinGo Live AI, GPU & Statistical Research Platform.

Provides:
- Health probes (/health/live, /health/ready) and Prometheus /metrics exposition.
- Live ingestion status & control (/api/v1/feed, /sources, /time, /ingestion/*).
- Verified dataset queries & GPU statistical diagnostics (/api/v1/records, /api/v1/analysis/statistical).
- Live Next-1 & Next-5 AI/GPU/Markov forecasts & continuous training controls (/api/v1/forecast/live, /api/v1/training/live/*).
- Process Stop-All & Kill Switch orchestration (/api/v1/system/stop-all, /api/v1/system/kill).
- 22-family ML/DL benchmark execution & GPU compute queue (/api/v1/models*, /training/jobs*, /gpu/status).
- Evaluation ledger, HPO experiment history, alerts, validated parameters, and DR backups.
- RBAC authentication, correlation IDs, security headers, and sliding-window rate limiting.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import hmac
import json
import logging
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Literal, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import PlainTextResponse
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from analytics.gpu_models import get_gpu_accelerator_info
from analytics.probability import entropy_analysis
from analytics.randomness import binomial_balance, chi_square_uniformity
from analytics.sequences import runs_test
from compute.gpu_manager import GPUComputeManager, get_gpu_compute_manager
from core.security import sanitize_log_message
from database.connection import get_db_path, scoped_connection
from database.repository import compute_dataframe_sha256, load_all_records
from database.schema import initialize_schema
from exports.json_export import _sanitize_for_json
from ml.registry_models import FAST_CORE_FAMILIES, MODEL_CATALOG, list_model_families, run_unified_model_benchmark
from mlops.evaluation_ledger import EvaluationLedger
from mlops.experiments import ExperimentManager
from mlops.registry import ModelRegistry
from operations.backup_dr import BackupDRManager
from operations.auth import RBACManager
from operations.notifications import NotificationManager
from operations.parameters import PARAMETER_SPECS, ParameterManager
from operations.process_control import get_system_processes_status, register_process, stop_all_processes
from operations.watchdog import WatchdogManager
from services.alert_dispatcher import AlertDispatcher
from services.edge_publisher import build_sanitized_public_snapshot, load_project_env_file
from services.fetcher import WinGoDataFetcher, get_fetcher
from services.live_trainer import ContinuousLiveTrainer, get_live_trainer
from services.system_monitor import (
    get_system_snapshot,
    inc_counter,
    new_correlation_id,
    record_latency,
    render_prometheus_metrics,
)
from time_service.clock import IST_DISPLAY_LABEL, filter_frame_by_time_window, format_ist_timestamp, get_time_service

logger = logging.getLogger(__name__)


def _apply_security_headers(resp: Response, correlation_id: str) -> Response:
    resp.headers["X-Correlation-ID"] = correlation_id
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Cache-Control"] = "no-store"
    resp.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    resp.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none';"
    resp.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    resp.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    resp.headers["X-XSS-Protection"] = "1; mode=block"
    return resp
class ParameterUpdatePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    group: str = Field(..., min_length=1, max_length=64)
    key: str = Field(..., min_length=1, max_length=64)
    value: Any
    reason: Optional[str] = Field(default=None, max_length=300)


class BackupCreatePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    notes: Optional[str] = Field(default=None, max_length=300)


class BenchmarkRunPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    families: Optional[list[str]] = None
    channel_id: Optional[str] = Field(default=None, max_length=64)
    window: str = Field(default="all", max_length=32)
    calibration_method: Literal["temperature", "platt", "isotonic"] = "temperature"
    prefer_gpu: bool = True
    record_to_ledger: bool = True


class AlertAckPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    actor: Optional[str] = Field(default=None, max_length=64)


class LiveTrainingStartPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    gpu_mode: Literal["default", "pro", "high_performance"] = "default"
    auto_learn: bool = True
    prefer_gpu: bool = True
    run_immediate: bool = True


class TelegramTogglePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool


class TelegramModePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["continuous", "sniper_only"]


def _telegram_status_snapshot(disp: AlertDispatcher) -> dict[str, Any]:
    """Return non-secret Telegram broadcast status for privileged operators."""
    endpoints = [disp.chat_id] + [x for x in disp.extra_chats if x and x != disp.chat_id]
    active_endpoints = [x for x in endpoints if x]
    return {
        "enabled": disp.is_enabled(),
        "mode": disp.get_mode(),
        "channel_title": disp.channel_title or "WinGo Live Signals",
        "endpoints_count": len(active_endpoints),
        "last_dispatched_period": disp.get_last_dispatched_period() or "",
        "bot_handle": "@MyWinGoSniperBot",
        "timezone": IST_DISPLAY_LABEL,
    }


class _SlidingRateLimiter:
    def __init__(self, max_requests_per_minute: int = 120, max_clients: int = 4096) -> None:
        self.max_requests = max(1, int(max_requests_per_minute))
        self.max_clients = max(128, int(max_clients))
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = {}
        self._ops: int = 0

    def allow(self, client_key: str) -> bool:
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            self._ops += 1
            if self._ops % 256 == 0 or len(self._hits) > self.max_clients:
                stale = [k for k, dq in self._hits.items() if not dq or dq[-1] < cutoff]
                for k in stale:
                    del self._hits[k]
                if len(self._hits) > self.max_clients:
                    oldest_key = min(self._hits, key=lambda k: self._hits[k][-1] if self._hits[k] else 0.0)
                    del self._hits[oldest_key]
            q = self._hits.setdefault(client_key, deque())
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                return False
            q.append(now)
            return True


def _serialize_records(df: Any) -> list[dict[str, Any]]:
    if df is None or getattr(df, "empty", True):
        return []
    out: list[dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        clean_row: dict[str, Any] = {}
        for k, v in row.items():
            if v is None or v is pd.NA or v is pd.NaT:
                clean_row[k] = None
            elif isinstance(v, (float,)) and not math.isfinite(v):
                clean_row[k] = None
            else:
                try:
                    if pd.isna(v):
                        clean_row[k] = None
                        continue
                except (TypeError, ValueError):
                    pass
                if hasattr(v, "isoformat"):
                    clean_row[k] = v.isoformat()
                else:
                    clean_row[k] = _sanitize_for_json(v)
        out.append(clean_row)
    return out


def _extract_verified_client_key(request: Request, tunnel_secret: str) -> tuple[str, bool, bool]:
    """Return (rate_limit_key, has_proxy_headers, tunnel_authorized) without allowing header spoofing."""
    client_host = request.client.host if request.client else "unknown"
    proxy_headers = (
        "cf-connecting-ip",
        "cf-ray",
        "x-forwarded-for",
        "forwarded",
        "cf-access-jwt-assertion",
    )
    has_proxy_hdr = any(bool(request.headers.get(h)) for h in proxy_headers)
    if not has_proxy_hdr:
        return client_host, False, True

    if tunnel_secret:
        provided = request.headers.get("X-WinGo-Tunnel-Secret", "")
        if not provided or not hmac.compare_digest(provided, tunnel_secret):
            return f"untrusted:{client_host}", True, False
        cf_ip = (request.headers.get("CF-Connecting-IP") or "").strip()
        xff = (request.headers.get("X-Forwarded-For") or "").split(",")[0].strip()
        return (cf_ip or xff or client_host), True, True

    if os.environ.get("WINGO_TRUST_CF_HEADERS", "0") == "1":
        cf_ip = (request.headers.get("CF-Connecting-IP") or "").strip()
        xff = (request.headers.get("X-Forwarded-For") or "").split(",")[0].strip()
        return (cf_ip or xff or client_host), True, True

    return f"proxied:{client_host}", True, True


def create_app(
    *,
    db_path: Optional[str | Path] = None,
    fetcher: Optional[WinGoDataFetcher] = None,
    gpu_manager: Optional[GPUComputeManager] = None,
    param_manager: Optional[ParameterManager] = None,
    rbac_manager: Optional[RBACManager] = None,
    notification_manager: Optional[NotificationManager] = None,
    watchdog: Optional[WatchdogManager] = None,
    backup_manager: Optional[BackupDRManager] = None,
    rate_limit_per_min: int = 180,
) -> FastAPI:
    """Create a fully wired, dependency-injectable FastAPI application instance."""
    resolved_db = Path(db_path).resolve() if db_path is not None else get_db_path()
    params = param_manager or ParameterManager(resolved_db)
    rbac = rbac_manager or RBACManager(resolved_db)
    notifier = notification_manager or NotificationManager(resolved_db)
    wd = watchdog or WatchdogManager(notifier=notifier)
    backups = backup_manager or BackupDRManager(resolved_db)
    gpu_mgr = gpu_manager or get_gpu_compute_manager()
    trainer = get_live_trainer(resolved_db) if db_path is None else ContinuousLiveTrainer(db_path=resolved_db)
    limiter = _SlidingRateLimiter(max_requests_per_minute=rate_limit_per_min)

    def _get_fetcher() -> WinGoDataFetcher:
        if fetcher is not None:
            return fetcher
        return get_fetcher(db_path=resolved_db)

    if "uvicorn" in " ".join(sys.argv).lower() and db_path is None:
        register_process("api", os.getpid(), metadata={"host": "127.0.0.1", "port": 8000})

    wd.register_component("api", stall_timeout_seconds=120.0)
    wd.register_component("database", stall_timeout_seconds=120.0)

    hardened_mode = os.environ.get("WINGO_PUBLIC_HARDENED", "0") == "1"
    tunnel_secret = os.environ.get("WINGO_TUNNEL_SHARED_SECRET", "")

    api = FastAPI(
        title="WinGo Live AI, GPU & Statistical Research API",
        version="5.0.0",
        description="Live Next-1/Next-10 AI/GPU/Markov forecasting, time-synchronized IST ingestion, 24-family ML/DL benchmark & process control API.",
        docs_url=None if hardened_mode else "/docs",
        redoc_url=None if hardened_mode else "/redoc",
        openapi_url=None if hardened_mode else "/openapi.json",
    )

    @api.middleware("http")
    async def _security_and_telemetry_middleware(request: Request, call_next: Any) -> Response:
        t0 = time.perf_counter()
        cid = request.headers.get("X-Correlation-ID") or new_correlation_id()
        rate_key, has_proxy_hdr, tunnel_authorized = _extract_verified_client_key(request, tunnel_secret)
        if has_proxy_hdr and not tunnel_authorized:
            return _apply_security_headers(
                Response(
                    content='{"detail":"Untrusted proxy tunnel credentials"}',
                    status_code=403,
                    media_type="application/json",
                ),
                cid,
            )
        if not request.url.path.startswith("/health") and not limiter.allow(rate_key):
            return _apply_security_headers(
                Response(
                    content='{"detail":"Rate limit exceeded"}',
                    status_code=429,
                    media_type="application/json",
                    headers={"Retry-After": "60"},
                ),
                cid,
            )
        resp = await call_next(request)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        record_latency("api_request", elapsed_ms)
        wd.heartbeat("api", detail=f"{request.method} {request.url.path}")
        return _apply_security_headers(resp, cid)

    def _extract_token(
        authorization: Optional[str] = Header(default=None),
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> Optional[str]:
        if x_api_key:
            return x_api_key.strip()
        if authorization and authorization.lower().startswith("bearer "):
            return authorization[7:].strip()
        return None

    def _auth_dependency(required_role: str):
        def _checker(
            request: Request,
            token: Optional[str] = Depends(_extract_token),
        ) -> dict[str, str]:
            if hasattr(params, "refresh_if_stale"):
                params.refresh_if_stale()
            client_host = request.client.host if request.client else "unknown"
            _, has_proxy_hdr, tunnel_authorized = _extract_verified_client_key(request, tunnel_secret)
            if has_proxy_hdr and not tunnel_authorized:
                raise HTTPException(status_code=403, detail="Untrusted proxy tunnel credentials.")
            cur_hardened = os.environ.get("WINGO_PUBLIC_HARDENED", "0") == "1" or hardened_mode
            is_local = (
                not cur_hardened
                and not has_proxy_hdr
                and client_host in {"127.0.0.1", "::1", "localhost", "testclient"}
            )
            auth_req = bool(params.get("operations", "auth_required")) or not is_local
            if token:
                ident = rbac.authenticate_token(token)
                if ident is None:
                    inc_counter("auth_denied_total")
                    rbac.log_audit_event(
                        actor="anonymous",
                        role="none",
                        action=f"{request.method} {request.url.path}",
                        status="denied_invalid_token",
                        resource=request.url.path,
                    )
                    raise HTTPException(status_code=401, detail="Invalid or disabled API token.")
                if not rbac.has_permission(ident["role"], required_role):
                    inc_counter("auth_denied_total")
                    rbac.log_audit_event(
                        actor=ident["username"],
                        role=ident["role"],
                        action=f"{request.method} {request.url.path}",
                        status="denied_insufficient_role",
                        resource=request.url.path,
                    )
                    raise HTTPException(
                        status_code=403,
                        detail=f"Role '{ident['role']}' lacks required '{required_role}' privilege.",
                    )
                return ident
            if auth_req:
                inc_counter("auth_denied_total")
                rbac.log_audit_event(
                    actor="anonymous",
                    role="none",
                    action=f"{request.method} {request.url.path}",
                    status="denied_missing_credentials",
                    resource=request.url.path,
                )
                raise HTTPException(status_code=401, detail="Authentication required.")
            if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
                sec_fetch = (request.headers.get("sec-fetch-site") or "").strip().lower()
                if sec_fetch == "cross-site":
                    raise HTTPException(status_code=403, detail="Cross-site loopback mutation rejected.")
                origin_hdr = (request.headers.get("origin") or "").strip().lower()
                if origin_hdr:
                    from urllib.parse import urlparse

                    parsed_host = (urlparse(origin_hdr).hostname or "").lower()
                    if parsed_host not in {"127.0.0.1", "localhost", "::1"}:
                        raise HTTPException(status_code=403, detail="Cross-origin loopback mutation rejected.")
            return {"username": "local_console", "role": "Admin"}

        return _checker

    # ------------------------------------------------------------------
    # Health & Prometheus Metrics
    # ------------------------------------------------------------------

    @api.get("/health")
    def health_root(response: Response) -> dict[str, Any]:
        """Root health probe combining liveness, readiness, and GPU snapshot."""
        ready_payload = health_ready(response)
        gpu_info = get_gpu_accelerator_info()
        return {
            "status": ready_payload.get("status", "unknown"),
            "database_ok": ready_payload.get("database_ok", False),
            "records_count": ready_payload.get("records_count", 0),
            "operational_mode": ready_payload.get("operational_mode", "UNKNOWN"),
            "gpu": {
                "cuda_available": gpu_info.get("cuda_available", False),
                "device_name": gpu_info.get("device_name", "Unknown"),
                "vram_gb": gpu_info.get("vram_gb", 0.0),
            },
            "timestamp_ist": ready_payload.get("timestamp_ist"),
            "timezone": IST_DISPLAY_LABEL,
        }

    @api.get("/health/live")
    def health_live() -> dict[str, Any]:
        now_u = datetime.now(timezone.utc)
        return {
            "status": "alive",
            "timestamp_utc": now_u.isoformat(),
            "timestamp_ist": format_ist_timestamp(now_u),
            "timezone": IST_DISPLAY_LABEL,
        }

    @api.get("/health/ready")
    def health_ready(response: Response) -> dict[str, Any]:
        db_ok = True
        records_count = 0
        try:
            if not resolved_db.exists():
                db_ok = True
            else:
                with scoped_connection(resolved_db, read_only=True, timeout=3.0) as conn:
                    tbl_rows = conn.execute(
                        "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'records'"
                    ).fetchall()
                    tbl = tbl_rows[0] if tbl_rows else None
                    if tbl and int(tbl[0]) > 0:
                        cnt_rows = conn.execute("SELECT COUNT(*) FROM records").fetchall()
                        row = cnt_rows[0] if cnt_rows else None
                        records_count = int(row[0]) if row else 0
            wd.record_success("database", detail=f"records={records_count}")
        except Exception as exc:
            db_ok = False
            wd.record_failure("database", str(exc))
        health = wd.evaluate_health(attempt_heal=False)
        ready = bool(db_ok and health["operational_mode"] in {"NORMAL", "DEGRADED"})
        if not ready:
            response.status_code = 503
        now_u = datetime.now(timezone.utc)
        return {
            "status": "ready" if ready else "not_ready",
            "database_ok": db_ok,
            "records_count": records_count,
            "operational_mode": health["operational_mode"],
            "timestamp_utc": now_u.isoformat(),
            "timestamp_ist": format_ist_timestamp(now_u),
            "timezone": IST_DISPLAY_LABEL,
        }

    @api.get("/metrics", response_class=PlainTextResponse)
    def prometheus_metrics(request: Request, token: Optional[str] = Depends(_extract_token)) -> str:
        _, has_proxy_hdr, _ = _extract_verified_client_key(request, tunnel_secret)
        cur_hardened = os.environ.get("WINGO_PUBLIC_HARDENED", "0") == "1" or hardened_mode
        if cur_hardened or has_proxy_hdr:
            _auth_dependency("Viewer")(request=request, token=token)
        return render_prometheus_metrics()

    # ------------------------------------------------------------------
    # Live Feed, Sources, Time & Ingestion Controls
    # ------------------------------------------------------------------

    @api.get("/api/v1/feed")
    def get_feed(limit: int = Query(default=20, ge=1, le=200), _u: dict = Depends(_auth_dependency("Viewer"))) -> dict[str, Any]:
        f = _get_fetcher()
        return {
            "status": f.get_status(),
            "recent_rounds": f.get_recent_rounds(limit),
            "system": get_system_snapshot(),
            "timezone": IST_DISPLAY_LABEL,
        }

    @api.get("/api/v1/sources")
    def get_sources(_u: dict = Depends(_auth_dependency("Viewer"))) -> dict[str, Any]:
        f = _get_fetcher()
        return {"sources": f.source_manager.get_status(), "websocket": f.ws_client.get_status()}

    @api.get("/api/v1/time")
    def get_time_sync(_u: dict = Depends(_auth_dependency("Viewer"))) -> dict[str, Any]:
        ts = get_time_service()
        f = _get_fetcher()
        now_u = ts.utc_now()
        return {
            "time_calibration": ts.get_snapshot().to_dict(),
            "utc_now": now_u.isoformat(),
            "ist_now": format_ist_timestamp(now_u),
            "timezone": IST_DISPLAY_LABEL,
            "clock_sync": f.get_live_clock_sync(timeout=1.5),
        }

    @api.post("/api/v1/ingestion/start")
    def ingestion_start(actor: dict = Depends(_auth_dependency("Operator"))) -> dict[str, Any]:
        f = _get_fetcher()
        started = f.start()
        rbac.log_audit_event(
            actor=actor["username"],
            role=actor["role"],
            action="ingestion_start",
            resource="/api/v1/ingestion/start",
            status="ok",
        )
        return {"started": started, "status": f.get_status()}

    @api.post("/api/v1/ingestion/stop")
    def ingestion_stop(actor: dict = Depends(_auth_dependency("Operator"))) -> dict[str, Any]:
        f = _get_fetcher()
        stopped = f.stop()
        rbac.log_audit_event(
            actor=actor["username"],
            role=actor["role"],
            action="ingestion_stop",
            resource="/api/v1/ingestion/stop",
            status="ok",
        )
        return {"stopped": stopped, "status": f.get_status()}

    @api.post("/api/v1/ingestion/pause")
    def ingestion_pause(actor: dict = Depends(_auth_dependency("Operator"))) -> dict[str, Any]:
        f = _get_fetcher()
        paused = f.pause()
        return {"paused": paused, "status": f.get_status()}

    @api.post("/api/v1/ingestion/resume")
    def ingestion_resume(actor: dict = Depends(_auth_dependency("Operator"))) -> dict[str, Any]:
        f = _get_fetcher()
        resumed = f.resume()
        return {"resumed": resumed, "status": f.get_status()}

    @api.post("/api/v1/ingestion/reconnect")
    def ingestion_reconnect(actor: dict = Depends(_auth_dependency("Operator"))) -> dict[str, Any]:
        f = _get_fetcher()
        res = f.reconnect()
        return {"reconnect_result": res, "status": f.get_status()}

    @api.post("/api/v1/ingestion/sync-now")
    def ingestion_sync_now(actor: dict = Depends(_auth_dependency("Operator"))) -> dict[str, Any]:
        f = _get_fetcher()
        res = f.tick_once()
        return {"sync_result": res, "status": f.get_status()}

    # ------------------------------------------------------------------
    # Records & Retrospective Statistical Analysis
    # ------------------------------------------------------------------

    @api.get("/api/v1/records")
    def get_records(
        channel_id: Optional[str] = Query(default=None),
        window: str = Query(default="all"),
        start_iso: Optional[str] = Query(default=None),
        end_iso: Optional[str] = Query(default=None),
        limit: int = Query(default=200, ge=1, le=5000),
        _u: dict = Depends(_auth_dependency("Viewer")),
    ) -> dict[str, Any]:
        if not resolved_db.exists():
            return {"count": 0, "window": window, "records": []}
        with scoped_connection(resolved_db, read_only=True, timeout=5.0) as conn:
            df = load_all_records(conn)
        if channel_id and not df.empty and "channel_id" in df.columns:
            df = df[df["channel_id"] == channel_id].reset_index(drop=True)
        filtered, win_meta = filter_frame_by_time_window(df, window=window, custom_start=start_iso, custom_end=end_iso)
        tail = filtered.tail(limit)
        return {
            "count": int(len(filtered)),
            "returned": int(len(tail)),
            "window": window,
            "window_meta": win_meta,
            "channel_id": channel_id,
            "records": _serialize_records(tail),
        }

    @api.get("/api/v1/analysis/statistical")
    def get_statistical_analysis(
        channel_id: Optional[str] = Query(default=None),
        window: str = Query(default="all"),
        _u: dict = Depends(_auth_dependency("Viewer")),
    ) -> dict[str, Any]:
        if not resolved_db.exists():
            return {"status": "empty", "count": 0}
        with scoped_connection(resolved_db, read_only=True, timeout=5.0) as conn:
            df = load_all_records(conn)
        if channel_id and not df.empty and "channel_id" in df.columns:
            df = df[df["channel_id"] == channel_id].reset_index(drop=True)
        df, win_meta = filter_frame_by_time_window(df, window=window)
        if df.empty or len(df) < 10:
            return {"status": "insufficient_data", "count": int(len(df)), "window_meta": win_meta}
        chi2 = chi_square_uniformity(df)
        binom = binomial_balance(df)
        runs = runs_test(df)
        ent = entropy_analysis(df)
        return {
            "status": "completed",
            "mode": "retrospective_statistical_audit",
            "count": int(len(df)),
            "window": window,
            "chi_square_digits": chi2,
            "binomial_big_small": binom,
            "runs_big_small": runs,
            "shannon_entropy": ent,
        }

    # ------------------------------------------------------------------
    # ML/DL Models, Benchmarks, GPU & MLOps Ledger
    # ------------------------------------------------------------------

    @api.get("/api/v1/models/families")
    def api_model_families(_u: dict = Depends(_auth_dependency("Viewer"))) -> dict[str, Any]:
        return {
            "count": len(MODEL_CATALOG),
            "fast_core_families": list(FAST_CORE_FAMILIES),
            "families": list_model_families(),
        }

    @api.get("/api/v1/models")
    def api_list_registered_models(
        family: Optional[str] = Query(default=None),
        _u: dict = Depends(_auth_dependency("Viewer")),
    ) -> dict[str, Any]:
        reg = ModelRegistry(resolved_db)
        rows = reg.list_models(family=family)
        return {"count": int(len(rows)), "models": rows}

    @api.post("/api/v1/models/benchmark")
    def api_run_model_benchmark(
        payload: BenchmarkRunPayload,
        actor: dict = Depends(_auth_dependency("Operator")),
    ) -> dict[str, Any]:
        if not resolved_db.exists():
            raise HTTPException(status_code=404, detail="Database has no verified records yet.")
        with scoped_connection(resolved_db, read_only=True, timeout=5.0) as conn:
            df = load_all_records(conn)
        if payload.channel_id and not df.empty and "channel_id" in df.columns:
            df = df[df["channel_id"] == payload.channel_id].reset_index(drop=True)
        df, _win_meta = filter_frame_by_time_window(df, window=payload.window)
        bench = run_unified_model_benchmark(
            df,
            families=payload.families or list(FAST_CORE_FAMILIES),
            calibration_method=payload.calibration_method,
            prefer_gpu=payload.prefer_gpu,
        )
        if payload.record_to_ledger and bench.get("status") == "completed":
            EvaluationLedger(resolved_db).record_benchmark_results(
                bench,
                dataset_hash=compute_dataframe_sha256(df),
                channel_id=payload.channel_id or "all",
            )
        rbac.log_audit_event(
            actor=actor["username"],
            role=actor["role"],
            action="run_benchmark",
            resource="/api/v1/models/benchmark",
            status=str(bench.get("status", "unknown")),
            details={"families": payload.families, "window": payload.window},
        )
        out = {k: v for k, v in bench.items() if k != "fitted_models"}
        return _sanitize_for_json(out)

    @api.get("/api/v1/gpu/status")
    def api_gpu_status(_u: dict = Depends(_auth_dependency("Viewer"))) -> dict[str, Any]:
        snap = gpu_mgr.get_hardware_snapshot(run_library_smoke=False).to_dict()
        return {"hardware": snap, "jobs": gpu_mgr.list_jobs(limit=20)}

    @api.get("/api/v1/training/jobs")
    def api_list_training_jobs(_u: dict = Depends(_auth_dependency("Viewer"))) -> dict[str, Any]:
        return {"jobs": gpu_mgr.list_jobs(limit=50)}

    @api.post("/api/v1/training/jobs/{job_id}/{action}")
    def api_control_training_job(
        job_id: str,
        action: str,
        actor: dict = Depends(_auth_dependency("Operator")),
    ) -> dict[str, Any]:
        act = action.lower().strip()
        if act == "pause":
            ok = gpu_mgr.pause_job(job_id)
        elif act == "resume":
            ok = gpu_mgr.resume_job(job_id)
        elif act == "cancel":
            ok = gpu_mgr.cancel_job(job_id)
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported job action '{action}'")
        if not ok:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found or not mutable.")
        rbac.log_audit_event(actor=actor["username"], role=actor["role"], action=f"job_{act}", resource=job_id, status="ok")
        return {"job_id": job_id, "action": act, "applied": True, "job": gpu_mgr.get_job(job_id)}

    @api.get("/api/v1/evaluation/ledger")
    def api_evaluation_ledger(
        family: Optional[str] = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
        _u: dict = Depends(_auth_dependency("Viewer")),
    ) -> dict[str, Any]:
        df = EvaluationLedger(resolved_db).list_evaluations(model_family=family, limit=limit)
        return {"count": int(len(df)), "entries": _serialize_records(df)}

    @api.get("/api/v1/experiments")
    def api_experiments(limit: int = Query(default=100, ge=1, le=500), _u: dict = Depends(_auth_dependency("Viewer"))) -> dict[str, Any]:
        df = ExperimentManager(resolved_db).list_experiments(limit=limit)
        return {"count": int(len(df)), "experiments": _serialize_records(df)}

    # ------------------------------------------------------------------
    # Operations: Watchdog, Alerts, Parameters & Backups
    # ------------------------------------------------------------------

    @api.get("/api/v1/watchdog")
    def api_watchdog_status(_u: dict = Depends(_auth_dependency("Viewer"))) -> dict[str, Any]:
        return wd.evaluate_health(attempt_heal=False)

    @api.get("/api/v1/notifications")
    def api_notifications(
        unacknowledged_only: bool = Query(default=False),
        limit: int = Query(default=50, ge=1, le=500),
        _u: dict = Depends(_auth_dependency("Viewer")),
    ) -> dict[str, Any]:
        df = notifier.list_alerts(unacknowledged_only=unacknowledged_only, limit=limit)
        return {"count": int(len(df)), "alerts": _serialize_records(df)}

    @api.post("/api/v1/notifications/{alert_id}/ack")
    def api_ack_notification(
        alert_id: str,
        payload: Optional[AlertAckPayload] = None,
        actor: dict = Depends(_auth_dependency("Operator")),
    ) -> dict[str, Any]:
        _ = payload
        who = actor["username"]
        ok = notifier.acknowledge_alert(alert_id, actor=who)
        rbac.log_audit_event(
            actor=who,
            role=actor["role"],
            action="ack_notification",
            resource=alert_id,
            status="ok" if ok else "not_found",
        )
        return {"alert_id": alert_id, "acknowledged": ok}

    @api.get("/api/v1/parameters")
    def api_get_parameters(_u: dict = Depends(_auth_dependency("Viewer"))) -> dict[str, Any]:
        return {
            "values": params.get_all(),
            "specs": {f"{g}.{k}": s.to_dict() for (g, k), s in PARAMETER_SPECS.items()},
            "history": _serialize_records(params.get_history(limit=50)),
        }

    @api.post("/api/v1/parameters")
    def api_set_parameter(
        payload: ParameterUpdatePayload,
        actor: dict = Depends(_auth_dependency("Admin")),
    ) -> dict[str, Any]:
        try:
            res = params.set_parameter(
                payload.group,
                payload.key,
                payload.value,
                actor=actor["username"],
                reason=payload.reason or "api_update",
            )
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        rbac.log_audit_event(
            actor=actor["username"],
            role=actor["role"],
            action="update_parameter",
            resource=f"{payload.group}.{payload.key}",
            status="ok",
            details=res,
        )
        return res

    @api.get("/api/v1/backups")
    def api_list_backups(_u: dict = Depends(_auth_dependency("Viewer"))) -> dict[str, Any]:
        rows = backups.list_backups(limit=50)
        return {"count": len(rows), "backups": rows}

    @api.post("/api/v1/backups/create")
    def api_create_backup(
        payload: Optional[BackupCreatePayload] = None,
        actor: dict = Depends(_auth_dependency("Operator")),
    ) -> dict[str, Any]:
        try:
            if not resolved_db.exists():
                with scoped_connection(resolved_db, read_only=False, timeout=5.0) as conn:
                    initialize_schema(conn)
            manifest = backups.create_backup(notes=payload.notes if payload else None)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=sanitize_log_message(f"Backup creation failed: {type(exc).__name__}")) from exc
        rbac.log_audit_event(actor=actor["username"], role=actor["role"], action="create_backup", resource=manifest["backup_id"], status="ok")
        return manifest

    @api.post("/api/v1/backups/{backup_id}/verify")
    def api_verify_backup(backup_id: str, actor: dict = Depends(_auth_dependency("Operator"))) -> dict[str, Any]:
        try:
            res = backups.verify_restore_integrity(backup_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Backup snapshot not found") from exc
        return res

    # ------------------------------------------------------------------
    # Live Next-1 & Next-5 Forecasts, Simultaneous GPU Training & Kill Switch
    # ------------------------------------------------------------------

    @api.get("/api/v1/forecast/live")
    def api_forecast_live(
        refresh: bool = Query(default=False),
        gpu_mode: Optional[Literal["default", "pro", "high_performance"]] = Query(default=None),
        _u: dict = Depends(_auth_dependency("Viewer")),
    ) -> dict[str, Any]:
        if (refresh or gpu_mode is not None) and not rbac.has_permission(_u["role"], "Operator"):
            raise HTTPException(
                status_code=403,
                detail="Role lacks required 'Operator' privilege to refresh or change GPU mode.",
            )
        f = _get_fetcher()
        recs = f.get_live_recent_rounds(1)
        cur_p = str(recs[-1].get("period", "")) if recs else ""
        snap = None if refresh else trainer.get_latest_snapshot()
        if snap is None or refresh or trainer.is_snapshot_stale(snap, latest_period=cur_p):
            snap = trainer.train_and_forecast_once(
                gpu_mode=gpu_mode,
                force_retrain=bool(refresh),
            )
        snap_out = json.loads(json.dumps(dict(snap), default=str))
        snap_out["clock"] = f.get_live_clock_sync(timeout=1.5)
        snap_out["timezone"] = IST_DISPLAY_LABEL
        return snap_out

    @api.get("/api/v1/training/live/status")
    def api_training_live_status(_u: dict = Depends(_auth_dependency("Viewer"))) -> dict[str, Any]:
        return {
            "trainer": trainer.get_status(),
            "processes": get_system_processes_status(),
            "timezone": IST_DISPLAY_LABEL,
        }

    @api.post("/api/v1/training/live/start")
    def api_training_live_start(
        payload: Optional[LiveTrainingStartPayload] = None,
        actor: dict = Depends(_auth_dependency("Operator")),
    ) -> dict[str, Any]:
        cfg = payload or LiveTrainingStartPayload()
        try:
            params.set_parameter("mlops", "gpu_mode", cfg.gpu_mode, actor=actor["username"], reason="api_live_train_start")
            params.set_parameter("mlops", "auto_train_live", cfg.auto_learn, actor=actor["username"], reason="api_live_train_start")
        except Exception:
            pass
        st_res = trainer.start(
            gpu_mode=cfg.gpu_mode,
            auto_learn=cfg.auto_learn,
            prefer_gpu=cfg.prefer_gpu,
            run_immediate=cfg.run_immediate,
        )
        rbac.log_audit_event(actor=actor["username"], role=actor["role"], action="live_training_start", resource="/api/v1/training/live/start", status="ok")
        return {"started": True, "trainer": st_res, "timezone": IST_DISPLAY_LABEL}

    @api.post("/api/v1/training/live/stop")
    def api_training_live_stop(actor: dict = Depends(_auth_dependency("Operator"))) -> dict[str, Any]:
        stopped = trainer.stop()
        rbac.log_audit_event(actor=actor["username"], role=actor["role"], action="live_training_stop", resource="/api/v1/training/live/stop", status="ok")
        return {"stopped": stopped, "trainer": trainer.get_status(), "timezone": IST_DISPLAY_LABEL}

    @api.post("/api/v1/training/live/trigger")
    def api_training_live_trigger(
        payload: Optional[LiveTrainingStartPayload] = None,
        actor: dict = Depends(_auth_dependency("Operator")),
    ) -> dict[str, Any]:
        cfg = payload or LiveTrainingStartPayload()
        res = trainer.train_and_forecast_once(
            gpu_mode=cfg.gpu_mode,
            prefer_gpu=cfg.prefer_gpu,
            force_retrain=True,
        )
        rbac.log_audit_event(actor=actor["username"], role=actor["role"], action="live_training_trigger", resource="/api/v1/training/live/trigger", status="ok")
        return _sanitize_for_json(res)

    @api.get("/api/v1/system/status")
    def api_system_status(_u: dict = Depends(_auth_dependency("Viewer"))) -> dict[str, Any]:
        return get_system_processes_status()

    @api.post("/api/v1/system/stop-all")
    def api_system_stop_all(actor: dict = Depends(_auth_dependency("Operator"))) -> dict[str, Any]:
        trainer.stop()
        res = stop_all_processes(
            terminate_self=False,
            kill_external_services=True,
            kill_web_servers=False,
            extra_fetcher=_get_fetcher(),
            reason=f"api_stop_all:{actor['username']}",
        )
        rbac.log_audit_event(actor=actor["username"], role=actor["role"], action="system_stop_all", resource="/api/v1/system/stop-all", status="ok")
        return res

    @api.get("/api/v1/telegram/status")
    def api_telegram_status(_u: dict = Depends(_auth_dependency("Viewer"))) -> dict[str, Any]:
        return _telegram_status_snapshot(AlertDispatcher())

    @api.post("/api/v1/telegram/toggle")
    def api_telegram_toggle(
        payload: TelegramTogglePayload,
        actor: dict = Depends(_auth_dependency("Operator")),
    ) -> dict[str, Any]:
        disp = AlertDispatcher()
        disp.set_enabled(payload.enabled)
        res = _telegram_status_snapshot(disp)
        rbac.log_audit_event(actor=actor["username"], role=actor["role"], action="telegram_toggle", resource="/api/v1/telegram/toggle", status="ok", details={"enabled": res["enabled"]})
        return res

    @api.post("/api/v1/telegram/mode")
    def api_telegram_mode(
        payload: TelegramModePayload,
        actor: dict = Depends(_auth_dependency("Operator")),
    ) -> dict[str, Any]:
        disp = AlertDispatcher()
        disp.set_mode(payload.mode)
        res = _telegram_status_snapshot(disp)
        rbac.log_audit_event(actor=actor["username"], role=actor["role"], action="telegram_mode", resource="/api/v1/telegram/mode", status="ok", details={"mode": res["mode"]})
        return res

    @api.post("/api/v1/telegram/test")
    def api_telegram_test(actor: dict = Depends(_auth_dependency("Operator"))) -> dict[str, Any]:
        disp = AlertDispatcher()
        ok, msg = disp.send_test_alert()
        clean_msg = sanitize_log_message(str(msg))
        rbac.log_audit_event(actor=actor["username"], role=actor["role"], action="telegram_test", resource="/api/v1/telegram/test", status="ok" if ok else "failed")
        return {
            "ok": bool(ok),
            "message": "Test alert dispatched" if ok else (clean_msg or "Test alert delivery failed"),
            "status": _telegram_status_snapshot(disp),
        }

    @api.get("/api/v1/public/projection")
    def api_public_projection(
        limit: int = Query(default=30, ge=1, le=50),
        _u: dict = Depends(_auth_dependency("Viewer")),
    ) -> dict[str, Any]:
        """Return strictly sanitized projection safe for edge caching (never raw model/system/secret fields)."""
        f = _get_fetcher()
        recent = f.get_live_recent_rounds(limit)
        snap = trainer.get_latest_snapshot()
        clock_sync = f.get_live_clock_sync(timeout=1.5)
        try:
            from ml.scorecard import PredictionScorecardLedger

            sc_sum = PredictionScorecardLedger.get_instance().get_summary()
        except Exception:
            sc_sum = {}
        return build_sanitized_public_snapshot(
            snap,
            recent_draws=recent,
            scorecard_summary=sc_sum,
            clock_sync=clock_sync,
            max_draws=limit,
        )

    @api.post("/api/v1/system/kill")
    def api_system_kill(actor: dict = Depends(_auth_dependency("Admin"))) -> dict[str, Any]:
        rbac.log_audit_event(actor=actor["username"], role=actor["role"], action="system_kill", resource="/api/v1/system/kill", status="ok")
        trainer.stop()
        res = stop_all_processes(
            terminate_self=True,
            kill_external_services=True,
            kill_web_servers=True,
            extra_fetcher=_get_fetcher(),
            reason=f"api_kill_switch:{actor['username']}",
        )
        return res

    return api


if "pytest" not in sys.modules and "PYTEST_CURRENT_TEST" not in os.environ:
    load_project_env_file()
app = create_app()
