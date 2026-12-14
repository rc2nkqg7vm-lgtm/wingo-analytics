"""Slim Python CUDA/GBDT sidecar HTTP service for the Rust WinGo server.

Exposes only the compute-heavy PyTorch CUDA and gradient-boosting families
over localhost JSON (`127.0.0.1:8009`) so the Rust API server remains fast,
standalone, and gracefully degrades to pure-Rust Markov/HMM if unavailable.
"""

from __future__ import annotations

import argparse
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

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(min(length, 2_000_000))
        try:
            parsed = json.loads(raw.decode("utf-8"))
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}

    def do_GET(self) -> None:
        if self.path == "/health":
            from analytics.gpu_models import get_gpu_accelerator_info

            self._send_json(200, {"status": "alive", "gpu": get_gpu_accelerator_info()})
            return
        if self.path == "/gpu/status":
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
        if self.path == "/models/families":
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
        if self.path == "/forecast/live":
            from services.live_trainer import get_live_trainer

            trainer = get_live_trainer()
            snap = trainer.get_latest_snapshot() or {}
            self._send_json(200, snap)
            return
        self._send_json(404, {"detail": "not_found"})

    def do_POST(self) -> None:
        body = self._read_json_body()
        if self.path == "/models/benchmark":
            from database.connection import get_db_path, scoped_connection
            from database.repository import load_all_records
            from ml.registry_models import FAST_CORE_FAMILIES, run_unified_model_benchmark

            db = get_db_path()
            if not db.exists():
                self._send_json(404, {"detail": "no_database"})
                return
            with scoped_connection(db, read_only=True, timeout=5.0) as conn:
                df = load_all_records(conn)
            res = run_unified_model_benchmark(
                df,
                families=body.get("families") or list(FAST_CORE_FAMILIES),
                calibration_method=str(body.get("calibration_method") or "temperature"),
                prefer_gpu=bool(body.get("prefer_gpu", True)),
            )
            out = {k: v for k, v in res.items() if k != "fitted_models"}
            self._send_json(200, out)
            return
        if self.path == "/forecast/trigger":
            from services.live_trainer import get_live_trainer

            trainer = get_live_trainer()
            snap = trainer.train_and_forecast_once(
                gpu_mode=body.get("gpu_mode"),
                prefer_gpu=bool(body.get("prefer_gpu", True)),
                force_retrain=True,
            )
            self._send_json(200, snap)
            return
        self._send_json(404, {"detail": "not_found"})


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
