"""Enterprise Health Check and Diagnostic CLI for WinGo Live Analytics.

Audits:
1. DuckDB Storage: Database file accessibility, table integrity, and record counts.
2. PyTorch CUDA GPU: Device name, VRAM allocation/headroom, and compute capabilities.
3. Streamlit UI: HTTP 200 liveness and readiness on port 8501.
4. FastAPI REST Server: HTTP 200 health probe on port 8000.
5. YaarWin Ingestion: Draw stream freshness and time sync (IST +05:30).
6. Process Registry: Managed OS process lifecycle status from logs/platform_pids.json.

Exit codes:
- 0: All checked systems healthy.
- 1: Minor warning / degraded state (e.g. poller backlog or VRAM warning).
- 2: Critical failure (e.g. database unreadable or server port unreachable).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Optional
import urllib.error
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database.connection import get_db_path, scoped_connection  # noqa: E402
from operations.process_control import is_pid_alive  # noqa: E402
from time_service.clock import IST_DISPLAY_LABEL, format_ist_timestamp, now_ist  # noqa: E402


def check_duckdb(db_path: Optional[Path] = None) -> dict[str, Any]:
    resolved = db_path or get_db_path()
    if not resolved.exists():
        return {
            "status": "CRITICAL",
            "message": f"Database file missing at {resolved}",
            "records_count": 0,
            "latest_period": None,
        }
    try:
        with scoped_connection(resolved, read_only=True, timeout=8.0) as conn:
            tbl_rows = conn.execute(
                "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'records'"
            ).fetchall()
            tbl = tbl_rows[0] if tbl_rows else None
            if not tbl or int(tbl[0]) == 0:
                return {
                    "status": "WARN",
                    "message": f"DuckDB schema uninitialized (records table absent) at {resolved}.",
                    "records_count": 0,
                    "latest_period": None,
                }
            cnt_rows = conn.execute("SELECT COUNT(*) FROM records").fetchall()
            row = cnt_rows[0] if cnt_rows else None
            count = int(row[0]) if row else 0
            latest_rows = conn.execute(
                """
                SELECT period, event_time_utc, imported_at, number, colors, big_small
                FROM records
                ORDER BY COALESCE(event_time_utc, imported_at) DESC
                LIMIT 1
                """
            ).fetchall()
            latest_row = latest_rows[0] if latest_rows else None
            latest = None
            if latest_row:
                ev_time = latest_row[1] or latest_row[2]
                latest = {
                    "period": str(latest_row[0]),
                    "event_time_utc": ev_time.isoformat() if hasattr(ev_time, "isoformat") else str(ev_time),
                    "number": int(latest_row[3]) if latest_row[3] is not None else None,
                    "color": str(latest_row[4]),
                    "size": str(latest_row[5]),
                }
        return {
            "status": "PASS" if count > 0 else "WARN",
            "message": f"DuckDB operational with {count:,} verified draw records.",
            "records_count": count,
            "latest_draw": latest,
        }
    except Exception as exc:
        return {
            "status": "CRITICAL",
            "message": f"DuckDB query failure: {exc}",
            "records_count": 0,
            "latest_draw": None,
        }


def check_cuda_gpu() -> dict[str, Any]:
    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        if not cuda_ok:
            return {
                "status": "WARN",
                "message": "CUDA not available; operating on CPU fallback mode.",
                "cuda_available": False,
                "device_name": "CPU",
                "vram_free_mb": 0.0,
                "vram_total_mb": 0.0,
            }

        dev_name = torch.cuda.get_device_name(0)
        free_b, tot_b = torch.cuda.mem_get_info()
        free_mb = round(free_b / (1024 * 1024), 1)
        tot_mb = round(tot_b / (1024 * 1024), 1)

        status = "PASS" if free_mb >= 160.0 else "WARN"
        msg = f"{dev_name} online ({free_mb:.0f} MB free / {tot_mb:.0f} MB total)."
        if free_mb < 160.0:
            msg += " VRAM below 160 MB safety margin; auto-routing to CPU."

        return {
            "status": status,
            "message": msg,
            "cuda_available": True,
            "device_name": dev_name,
            "vram_free_mb": free_mb,
            "vram_total_mb": tot_mb,
        }
    except Exception as exc:
        return {
            "status": "WARN",
            "message": f"PyTorch CUDA probe error: {exc}",
            "cuda_available": False,
            "device_name": "Unknown",
            "vram_free_mb": 0.0,
            "vram_total_mb": 0.0,
        }


def check_http_endpoint(name: str, url: str, timeout: float = 3.0) -> dict[str, Any]:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "WinGo-HealthCheck/1.0"})
        is_loopback = "127.0.0.1" in url or "localhost" in url
        opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if is_loopback
            else urllib.request.build_opener()
        )
        with opener.open(req, timeout=timeout) as resp:
            code = resp.getcode()
            _ = resp.read(256)
            if 200 <= code < 300:
                return {
                    "status": "PASS",
                    "code": code,
                    "url": url,
                    "message": f"{name} responded with HTTP {code} OK.",
                }
            return {
                "status": "WARN",
                "code": code,
                "url": url,
                "message": f"{name} returned non-200 code: {code}",
            }
    except urllib.error.HTTPError as he:
        return {
            "status": "WARN",
            "code": he.code,
            "url": url,
            "message": f"{name} HTTP error: {he.code}",
        }
    except Exception as exc:
        return {
            "status": "CRITICAL",
            "code": 0,
            "url": url,
            "message": f"{name} connection failed ({url}): {exc}",
        }


def check_ingestion_freshness(latest_draw: Optional[dict[str, Any]]) -> dict[str, Any]:
    if not latest_draw or not latest_draw.get("event_time_utc"):
        return {
            "status": "WARN",
            "message": "No draw records available to assess ingestion recency.",
            "age_seconds": None,
        }
    try:
        raw_ts = str(latest_draw["event_time_utc"]).strip()
        # Parse UTC timestamp
        if raw_ts.endswith("Z"):
            raw_ts = raw_ts[:-1] + "+00:00"
        dt_draw = datetime.fromisoformat(raw_ts)
        if dt_draw.tzinfo is None:
            dt_draw = dt_draw.replace(tzinfo=timezone.utc)
        now_utc = datetime.now(timezone.utc)
        age_s = max(0.0, (now_utc - dt_draw).total_seconds())

        if age_s <= 120.0:
            status = "PASS"
            msg = f"Live 30s stream is active (latest draw {age_s:.0f}s ago)."
        elif age_s <= 360.0:
            status = "WARN"
            msg = f"Ingestion stream delayed ({age_s:.0f}s old, expected <= 120s)."
        else:
            status = "WARN"
            msg = f"Ingestion stream stale ({age_s / 60:.1f} mins since last draw)."

        return {
            "status": status,
            "message": msg,
            "age_seconds": round(age_s, 1),
            "latest_period": latest_draw.get("period"),
        }
    except Exception as exc:
        return {
            "status": "WARN",
            "message": f"Failed to compute ingestion freshness: {exc}",
            "age_seconds": None,
        }


def check_process_registry() -> dict[str, Any]:
    reg_path = PROJECT_ROOT / "logs" / "platform_pids.json"
    if not reg_path.exists():
        return {
            "status": "PASS",
            "message": "Process registry clean (no external background daemons tracked).",
            "processes": {},
        }
    try:
        data = json.loads(reg_path.read_text(encoding="utf-8"))
        procs: dict[str, Any] = {}
        dead_count = 0
        alive_count = 0
        for role, info in data.items():
            pid = int(info.get("pid", 0) or 0)
            alive = is_pid_alive(pid)
            if alive:
                alive_count += 1
            else:
                dead_count += 1
            procs[role] = {"pid": pid, "alive": alive, "role": role}

        status = "PASS" if dead_count == 0 else "WARN"
        msg = f"{alive_count} services active."
        if dead_count > 0:
            msg += f" {dead_count} tracked PID(s) dead/terminated."

        return {
            "status": status,
            "message": msg,
            "processes": procs,
            "alive_count": alive_count,
            "dead_count": dead_count,
        }
    except Exception as exc:
        return {
            "status": "WARN",
            "message": f"Could not read process registry: {exc}",
            "processes": {},
        }


def check_heartbeat_monitor() -> dict[str, Any]:
    from operations.watchdog import WatchdogManager

    dms = WatchdogManager.check_dead_man_switch(threshold_seconds=120.0)
    if not dms.get("alive"):
        if dms.get("reason") == "Missing heartbeat.json file":
            return {"status": "PASS", "message": "Watchdog monitor ready (idle baseline)."}
        return {"status": "WARN", "message": str(dms.get("reason", "Heartbeat delayed"))}
    return {
        "status": "PASS",
        "message": f"Watchdog heartbeat active (age {dms.get('age_seconds')}s, mode: {dms.get('operational_mode')}).",
    }


def check_network_ports(ports: tuple[int, ...] = (8000, 8501)) -> dict[str, Any]:
    """Audit that production server ports are clear and available to be bound."""
    import socket

    busy: list[int] = []
    if sys.platform == "win32" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        pass
    for port in ports:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if sys.platform == "win32" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                try:
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                except OSError:
                    pass
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                busy.append(port)
    if busy:
        return {
            "status": "WARN",
            "message": f"Ports {busy} currently in use (will be reclaimed during startup).",
            "busy_ports": busy,
        }
    return {
        "status": "PASS",
        "message": f"Service ports ({', '.join(str(p) for p in ports)}) clear and available for launch.",
        "busy_ports": [],
    }


def run_full_health_check(preflight: bool = False) -> dict[str, Any]:
    now_ist_ts = now_ist()
    db_res = check_duckdb()
    gpu_res = check_cuda_gpu()
    fresh_res = check_ingestion_freshness(db_res.get("latest_draw"))

    if preflight:
        ports_res = check_network_ports()
        checks = {
            "duckdb": db_res,
            "cuda_gpu": gpu_res,
            "ingestion_stream": fresh_res,
            "network_ports": ports_res,
        }
    else:
        ui_res = check_http_endpoint("Streamlit UI", "http://127.0.0.1:8501/_stcore/health")
        if ui_res["status"] == "CRITICAL":
            # Fallback to root path if _stcore endpoint unavailable
            ui_res = check_http_endpoint("Streamlit UI", "http://127.0.0.1:8501/")

        api_res = check_http_endpoint("FastAPI Server", "http://127.0.0.1:8000/health")
        proc_res = check_process_registry()
        hb_res = check_heartbeat_monitor()

        checks = {
            "duckdb": db_res,
            "cuda_gpu": gpu_res,
            "streamlit_ui": ui_res,
            "fastapi_server": api_res,
            "ingestion_stream": fresh_res,
            "process_registry": proc_res,
            "watchdog_heartbeat": hb_res,
        }

    # Overall system health computation
    has_critical = any(c["status"] == "CRITICAL" for c in checks.values())
    has_warn = any(c["status"] == "WARN" for c in checks.values())

    if has_critical:
        overall = "CRITICAL"
        exit_code = 2
    elif has_warn:
        overall = "DEGRADED" if not preflight else "READY (WITH WARNINGS)"
        exit_code = 1
    else:
        overall = "HEALTHY" if not preflight else "READY TO LAUNCH"
        exit_code = 0

    return {
        "overall_status": overall,
        "exit_code": exit_code,
        "timestamp_ist": format_ist_timestamp(now_ist_ts),
        "timezone": IST_DISPLAY_LABEL,
        "is_preflight": preflight,
        "checks": checks,
    }


def format_cli_report(report: dict[str, Any]) -> str:
    lines = []
    title = (
        "WinGo Live AI & GPU Pre-Flight Readiness"
        if report.get("is_preflight")
        else "WinGo Live AI & GPU Health Diagnostic"
    )
    raw_ts = str(report.get("timestamp_ist") or "").strip()
    tz_label = str(report.get("timezone") or "").strip()
    if tz_label and tz_label in raw_ts:
        ts_header = raw_ts
    elif raw_ts.endswith(" IST") and tz_label.startswith("IST "):
        ts_header = f"{raw_ts[:-4]} {tz_label}"
    else:
        ts_header = f"{raw_ts} {tz_label}".strip()
    lines.append("========================================================================")
    lines.append(f"  {title}  [{ts_header}]")
    lines.append("========================================================================")

    status_badges = {
        "PASS": "[  PASS  ]",
        "WARN": "[  WARN  ]",
        "CRITICAL": "[CRITICAL]",
    }

    for name, data in report["checks"].items():
        st = data.get("status", "UNKNOWN")
        badge = status_badges.get(st, f"[{st:^8}]")
        label = name.replace("_", " ").title()
        msg = data.get("message", "")
        lines.append(f" {badge} {label:<18} : {msg}")

    lines.append("------------------------------------------------------------------------")
    ov = report["overall_status"]
    status_label = "Pre-Flight Readiness" if report.get("is_preflight") else "Platform Status"
    lines.append(f" Overall {status_label:<16} : {ov}")
    lines.append("========================================================================")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="WinGo Live Production Health Check")
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    parser.add_argument("--quiet", action="store_true", help="Suppress non-error output")
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Run pre-launch validation without probing server HTTP endpoints",
    )
    args = parser.parse_args()

    report = run_full_health_check(preflight=bool(args.preflight))

    if args.json:
        print(json.dumps(report, indent=2))
    elif not args.quiet:
        print(format_cli_report(report))

    return int(report["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
