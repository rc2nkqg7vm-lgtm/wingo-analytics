"""Slim Python CUDA/GBDT sidecar HTTP service for the Rust WinGo server.

Exposes only the compute-heavy PyTorch CUDA and gradient-boosting families
over localhost JSON (`127.0.0.1:8009`) so the Rust API server remains fast,
standalone, and gracefully degrades to pure-Rust Markov/HMM if unavailable.
"""

from __future__ import annotations

import argparse
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import sys
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

logger = logging.getLogger("wingo_ml_sidecar")
_ALLOWED_GPU_MODES = frozenset({"default", "pro", "high_performance"})
_ALLOWED_CALIBRATION = frozenset({"temperature", "platt", "isotonic", "none"})


def _safe_json_response(payload: Any) -> bytes:
    return json.dumps(payload, default=str).encode("utf-8")


class MLSidecarHandler(BaseHTTPRequestHandler):
    server_version = "WinGoMLSidecar/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug("sidecar %s", format % args)

    def _send_json(self, status: int, payload: Any) -> None:
        body = _safe_json_response(payload)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _check_secret(self) -> bool:
        expected = os.environ.get("WINGO_ML_SIDECAR_SECRET", "").strip()
        if not expected:
            return os.environ.get("WINGO_ML_SIDECAR_ALLOW_INSECURE", "0") == "1"
        provided = (self.headers.get("X-WinGo-Sidecar-Secret") or "").strip()
        return bool(provided and hmac.compare_digest(provided, expected))

    def _check_csrf_origin(self) -> bool:
        sec_fetch = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sec_fetch == "cross-site":
            return False
        origin = (self.headers.get("Origin") or "").strip().lower()
        if origin:
            from urllib.parse import urlparse

            host = (urlparse(origin).hostname or "").lower()
            if host not in {"127.0.0.1", "localhost", "::1"}:
                return False
        return True

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = (self.headers.get("Content-Length") or "0").strip()
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length < 0 or length > 2_000_000:
            raise ValueError("Content-Length out of range (max 2MB)")
        if length == 0:
            return {}
        ctype = (self.headers.get("Content-Type") or "").strip().lower()
        if "application/json" not in ctype:
            raise ValueError("Content-Type must be application/json")
        raw = self.rfile.read(length)
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("Request JSON must be an object")
        return parsed

    def do_GET(self) -> None:
        if not self._check_secret():
            self._send_json(403, {"detail": "unauthorized"})
            return
        route_path = self.path.split("?", 1)[0]
        try:
            if route_path == "/health":
                from analytics.gpu_models import get_gpu_accelerator_info

                self._send_json(200, {"status": "alive", "gpu": get_gpu_accelerator_info()})
                return
            if route_path == "/gpu/status":
                from compute.gpu_manager import get_gpu_compute_manager

                mgr = get_gpu_compute_manager()
                self._send_json(
                    200,
                    {
                        "hardware": mgr.get_hardware_snapshot(run_library_smoke=False).to_dict(),
                        "jobs": mgr.list_jobs(limit=20),
                    },
                )
                return
            if route_path == "/training/jobs":
                from compute.gpu_manager import get_gpu_compute_manager

                mgr = get_gpu_compute_manager()
                self._send_json(200, {"jobs": mgr.list_jobs(limit=50)})
                return
            if route_path == "/models/families":
                from ml.registry_models import FAST_CORE_FAMILIES, MODEL_CATALOG, list_model_families

                self._send_json(
                    200,
                    {
                        "count": len(MODEL_CATALOG),
                        "fast_core_families": list(FAST_CORE_FAMILIES),
                        "families": list_model_families(),
                    },
                )
                return
            if route_path == "/forecast/live":
                from services.live_trainer import get_live_trainer

                trainer = get_live_trainer()
                snap = trainer.get_latest_snapshot() or {}
                self._send_json(200, snap)
                return
            self._send_json(404, {"detail": "not_found"})
        except Exception as exc:
            logger.exception("Sidecar GET failed cleanly")
            self._send_json(500, {"detail": f"sidecar_error:{type(exc).__name__}"})

    def do_POST(self) -> None:
        if not self._check_secret():
            self._send_json(403, {"detail": "unauthorized"})
            return
        if not self._check_csrf_origin():
            self._send_json(403, {"detail": "cross_origin_rejected"})
            return
        try:
            body = self._read_json_body()
        except ValueError as exc:
            self._send_json(400, {"detail": str(exc)})
            return
        except Exception:
            self._send_json(400, {"detail": "Malformed JSON body"})
            return

        route_path = self.path.split("?", 1)[0]
        try:
            if route_path == "/models/benchmark":
                from database.connection import get_db_path, scoped_connection
                from database.repository import load_all_records
                from ml.registry_models import FAST_CORE_FAMILIES, MODEL_CATALOG, run_unified_model_benchmark

                cal_method = str(body.get("calibration_method") or "temperature").strip().lower()
                if cal_method not in _ALLOWED_CALIBRATION:
                    self._send_json(400, {"detail": "invalid_calibration_method"})
                    return
                raw_fams = body.get("families")
                families = [str(f) for f in raw_fams if str(f) in MODEL_CATALOG] if isinstance(raw_fams, list) else list(FAST_CORE_FAMILIES)
                db = get_db_path()
                if not db.exists():
                    self._send_json(404, {"detail": "no_database"})
                    return
                with scoped_connection(db, read_only=True, timeout=5.0) as conn:
                    df = load_all_records(conn)
                res = run_unified_model_benchmark(
                    df,
                    families=families,
                    calibration_method=cal_method,
                    prefer_gpu=bool(body.get("prefer_gpu", True)),
                )
                out = {k: v for k, v in res.items() if k != "fitted_models"}
                self._send_json(200, out)
                return
            if route_path == "/forecast/trigger":
                from services.live_trainer import get_live_trainer

                raw_mode = body.get("gpu_mode")
                if raw_mode is not None and str(raw_mode) not in _ALLOWED_GPU_MODES:
                    self._send_json(400, {"detail": "invalid_gpu_mode"})
                    return
                trainer = get_live_trainer()
                snap = trainer.train_and_forecast_once(
                    gpu_mode=str(raw_mode) if raw_mode is not None else None,
                    prefer_gpu=bool(body.get("prefer_gpu", True)),
                    force_retrain=True,
                )
                self._send_json(200, snap)
                return
            if route_path.startswith("/training/jobs/"):
                parts = [p for p in route_path.split("/") if p]
                if len(parts) == 4 and parts[0] == "training" and parts[1] == "jobs":
                    from compute.gpu_manager import get_gpu_compute_manager

                    job_id, action = parts[2], parts[3].lower().strip()
                    mgr = get_gpu_compute_manager()
                    if action == "pause":
                        ok = mgr.pause_job(job_id)
                    elif action == "resume":
                        ok = mgr.resume_job(job_id)
                    elif action == "cancel":
                        ok = mgr.cancel_job(job_id)
                    else:
                        self._send_json(400, {"detail": f"Unsupported job action '{action}'"})
                        return
                    if not ok:
                        self._send_json(404, {"detail": f"Job '{job_id}' not found or not mutable."})
                        return
                    self._send_json(200, {"job_id": job_id, "action": action, "applied": True, "job": mgr.get_job(job_id)})
                    return
            self._send_json(404, {"detail": "not_found"})
        except Exception as exc:
            logger.exception("Sidecar POST failed cleanly")
            self._send_json(500, {"detail": f"sidecar_error:{type(exc).__name__}"})


def main() -> int:
    parser = argparse.ArgumentParser(description="WinGo CUDA/GBDT ML Sidecar")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("WINGO_ML_SIDECAR_PORT", "8009")))
    parser.add_argument("--check", action="store_true", help="Verify GPU & imports and exit 0")
    args = parser.parse_args()

    if args.check:
        from analytics.gpu_models import get_gpu_accelerator_info
        from ml.registry_models import MODEL_CATALOG

        info = {
            "status": "ok",
            "gpu": get_gpu_accelerator_info(),
            "families": len(MODEL_CATALOG),
        }
        print(json.dumps(info, default=str))
        return 0

    server = ThreadingHTTPServer((args.host, args.port), MLSidecarHandler)
    logger.info("WinGo ML Sidecar listening on http://%s:%s", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
