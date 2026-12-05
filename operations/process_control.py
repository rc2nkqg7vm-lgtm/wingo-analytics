"""Process Lifecycle Control, Stop-All Orchestration & Kill Switch for WinGo Analytics.

Provides safe tracked PID management (logs/platform_pids.json), cooperative stop
signaling across GPU compute queues, continuous live training, in-process & external
pollers, and optional complete software termination (Kill Switch).
"""

from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any, Optional
import urllib.error
import urllib.request

from analytics.ml_tiers import clear_gpu_stop, request_gpu_stop
from compute.gpu_manager import get_gpu_compute_manager
from time_service.clock import IST_DISPLAY_LABEL, format_ist_timestamp

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = PROJECT_ROOT / "logs"
PID_REGISTRY_PATH = LOGS_DIR / "platform_pids.json"
STOP_SENTINEL_PATH = LOGS_DIR / ".stop_all"

_LOCK = threading.RLock()
_ACTIVE_FETCHER: Any = None


def register_active_fetcher(fetcher: Any) -> None:
    """Register the current process's active WinGoDataFetcher for coordinated shutdown."""
    global _ACTIVE_FETCHER
    with _LOCK:
        _ACTIVE_FETCHER = fetcher


def unregister_active_fetcher(fetcher: Any = None) -> None:
    global _ACTIVE_FETCHER
    with _LOCK:
        if fetcher is None or _ACTIVE_FETCHER is fetcher:
            _ACTIVE_FETCHER = None


def _read_registry() -> dict[str, dict[str, Any]]:
    if not PID_REGISTRY_PATH.exists():
        return {}
    try:
        data = json.loads(PID_REGISTRY_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_registry(data: dict[str, dict[str, Any]]) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = PID_REGISTRY_PATH.with_name(
        f"{PID_REGISTRY_PATH.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    try:
        os.replace(tmp, PID_REGISTRY_PATH)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def is_pid_alive(pid: int) -> bool:
    """Cross-platform check whether an OS PID is actively running."""
    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return False
    if pid_int <= 4:
        return False
    if sys.platform == "win32":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid_int)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong(0)
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid_int, 0)
        return True
    except OSError:
        return False


def register_process(role: str, pid: Optional[int] = None, *, metadata: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Record a managed platform service PID in logs/platform_pids.json."""
    proc_pid = int(pid if pid is not None else os.getpid())
    now_utc = datetime.now(timezone.utc)
    entry = {
        "role": str(role),
        "pid": proc_pid,
        "started_at_utc": now_utc.isoformat(),
        "started_at_ist": format_ist_timestamp(now_utc),
        "metadata": dict(metadata or {}),
    }
    with _LOCK:
        reg = _read_registry()
        reg[str(role)] = entry
        _write_registry(reg)
    return entry


def unregister_process(role: str, *, pid: Optional[int] = None) -> bool:
    """Remove a managed service role from logs/platform_pids.json if matching PID."""
    with _LOCK:
        reg = _read_registry()
        existing = reg.get(str(role))
        if existing is None:
            return False
        if pid is not None and int(existing.get("pid", -1)) != int(pid):
            return False
        reg.pop(str(role), None)
        _write_registry(reg)
        return True


def cleanup_dead_processes() -> int:
    """Purge stale or dead PIDs from platform_pids.json."""
    reg = _read_registry()
    cleaned = 0
    to_remove = [
        role
        for role, info in reg.items()
        if not is_pid_alive(int(info.get("pid", 0) or 0))
    ]
    for r in to_remove:
        reg.pop(r, None)
        cleaned += 1
    if cleaned > 0:
        _write_registry(reg)
    return cleaned


def clear_stop_sentinel() -> None:
    """Clear stop-all sentinel flag before starting or resuming platform workers."""
    clear_gpu_stop()
    cleanup_dead_processes()
    try:
        if STOP_SENTINEL_PATH.exists():
            STOP_SENTINEL_PATH.unlink()
    except OSError:
        pass


def write_stop_sentinel(reason: str = "operator_stop_all") -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    STOP_SENTINEL_PATH.write_text(
        json.dumps({"reason": reason, "timestamp_ist": format_ist_timestamp(datetime.now(timezone.utc))}),
        encoding="utf-8",
    )


def is_stop_sentinel_active() -> bool:
    return STOP_SENTINEL_PATH.exists()


def terminate_pid(pid: int) -> bool:
    """Safely terminate a tracked external process tree by PID (never kills current PID or OS PIDs)."""
    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return False
    if pid_int <= 4 or pid_int == os.getpid():
        return False
    if not is_pid_alive(pid_int):
        return False
    try:
        import psutil

        root = psutil.Process(pid_int)
        children = root.children(recursive=True)
        targets = [*children, root]
        for p in targets:
            try:
                p.terminate()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        _, alive = psutil.wait_procs(targets, timeout=1.5)
        for p in alive:
            try:
                p.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return True
    except Exception:
        pass
    if sys.platform == "win32":
        PROCESS_TERMINATE = 0x0001
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_TERMINATE, False, pid_int)
        if not handle:
            return False
        try:
            ok = bool(kernel32.TerminateProcess(handle, 1))
            return ok
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid_int, signal.SIGTERM)
        return True
    except OSError:
        return False


def _stop_live_trainer_safe() -> dict[str, Any]:
    try:
        from services.live_trainer import get_live_trainer
        trainer = get_live_trainer()
        stopped = trainer.stop()
        return {"trainer_stopped": bool(stopped)}
    except Exception as exc:
        return {"trainer_stopped": False, "detail": str(exc)[:160]}


def free_ports(ports: tuple[int, ...] = (8000, 8501)) -> list[int]:
    """Find and safely terminate WinGo processes listening on platform ports."""
    try:
        import psutil
    except ImportError:
        return []
    killed: list[int] = []
    current_pid = os.getpid()
    known_pids = {
        int(info.get("pid", 0) or 0)
        for info in _read_registry().values()
        if isinstance(info, dict)
    }
    wingo_markers = ("wingo_analytics", "api.server", "app.py", "run_poller.py", "streamlit", "uvicorn")
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            if proc.pid == current_pid or proc.pid in killed:
                continue
            for conn in proc.net_connections(kind="inet"):
                if conn.laddr and conn.laddr.port in ports and conn.status == "LISTEN":
                    is_known = proc.pid in known_pids
                    if not is_known:
                        try:
                            cmd_str = " ".join(proc.cmdline()).lower()
                            is_known = any(m in cmd_str for m in wingo_markers)
                        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                            is_known = False
                    if not is_known:
                        logger.warning("Skipping non-WinGo listener PID %d on port %s", proc.pid, conn.laddr.port)
                        break
                    if terminate_pid(proc.pid):
                        killed.append(proc.pid)
                    else:
                        proc.kill()
                        killed.append(proc.pid)
                    break
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            pass
    return killed


def get_system_processes_status() -> dict[str, Any]:
    """Inspect managed platform processes, GPU queue state, and stop flags."""
    with _LOCK:
        reg = _read_registry()
    cleaned: dict[str, dict[str, Any]] = {}
    for role, info in reg.items():
        pid = int(info.get("pid", 0) or 0)
        alive = is_pid_alive(pid)
        cleaned[role] = {**info, "alive": alive, "is_current_process": pid == os.getpid()}
    gpu_mgr = get_gpu_compute_manager()
    return {
        "checked_at_ist": format_ist_timestamp(datetime.now(timezone.utc)),
        "timezone": IST_DISPLAY_LABEL,
        "stop_sentinel_active": is_stop_sentinel_active(),
        "processes": cleaned,
        "gpu_status": gpu_mgr.get_status(),
    }


def stop_all_processes(
    *,
    terminate_self: bool = False,
    kill_external_services: bool = True,
    kill_web_servers: bool = False,
    extra_fetcher: Any = None,
    self_exit_delay_s: float = 0.65,
    reason: str = "operator_stop_all",
) -> dict[str, Any]:
    """Stop active background jobs, live trainers, pollers, and optionally terminate entire app.

    Parameters
    ----------
    terminate_self:
        When True (Kill Switch), schedules clean termination of this host process after flushing output.
    kill_external_services:
        Terminate standalone poller/worker processes registered in logs/platform_pids.json.
    kill_web_servers:
        Also terminate registered FastAPI (`api`) and Streamlit (`ui`) peer processes.
    """
    summary: dict[str, Any] = {
        "action": "kill_switch" if terminate_self else "stop_all_processes",
        "timestamp_ist": format_ist_timestamp(datetime.now(timezone.utc)),
        "timezone": IST_DISPLAY_LABEL,
        "terminated_pids": [],
        "stopped_roles": [],
        "gpu_jobs_cancelled": 0,
        "fetcher_stopped": False,
        "trainer_stopped": False,
        "self_exit_scheduled": False,
    }

    write_stop_sentinel(reason=reason)
    request_gpu_stop()

    try:
        gpu_mgr = get_gpu_compute_manager()
        gpu_res = gpu_mgr.stop_all_jobs()
        summary["gpu_jobs_cancelled"] = (
            int(gpu_res.get("cancelled", 0)) if isinstance(gpu_res, dict) else int(gpu_res or 0)
        )
    except Exception as exc:
        logger.debug("GPU stop_all_jobs warning: %s", exc)

    tr_res = _stop_live_trainer_safe()
    summary["trainer_stopped"] = bool(tr_res.get("trainer_stopped", False))

    for fobj in (extra_fetcher, _ACTIVE_FETCHER):
        if fobj is not None and hasattr(fobj, "stop"):
            try:
                if fobj.stop():
                    summary["fetcher_stopped"] = True
            except Exception as exc:
                logger.debug("Fetcher stop warning: %s", exc)

    target_roles = {"poller", "trainer"}
    if kill_web_servers or terminate_self:
        target_roles.update({"api", "ui"})
        port_killed = free_ports((8000, 8501))
        for p in port_killed:
            summary["terminated_pids"].append({"role": "zombie_port_owner", "pid": p})

    current_pid = os.getpid()
    if kill_external_services:
        with _LOCK:
            reg = _read_registry()
            remaining_reg: dict[str, dict[str, Any]] = {}
            for role, info in reg.items():
                pid = int(info.get("pid", 0) or 0)
                if role in target_roles and pid != current_pid:
                    if terminate_pid(pid):
                        summary["terminated_pids"].append({"role": role, "pid": pid})
                        summary["stopped_roles"].append(role)
                    elif not is_pid_alive(pid):
                        summary["stopped_roles"].append(role)
                    else:
                        remaining_reg[role] = info
                else:
                    remaining_reg[role] = info
            if terminate_self:
                remaining_reg = {}
            _write_registry(remaining_reg)

    if terminate_self:
        summary["self_exit_scheduled"] = True

        def _deferred_exit() -> None:
            time.sleep(max(0.1, float(self_exit_delay_s)))
            os._exit(0)

        t = threading.Thread(target=_deferred_exit, name="WinGoKillSwitchExit", daemon=True)
        t.start()

    return summary


def wait_and_activate_services(
    *,
    api_url: str = "http://127.0.0.1:8000",
    ui_url: str = "http://127.0.0.1:8501",
    timeout_s: float = 28.0,
) -> dict[str, Any]:
    """Wait briefly for local FastAPI & Streamlit startup and activate live GPU training."""
    deadline = time.monotonic() + max(2.0, float(timeout_s))
    api_ok = False
    ui_ok = False
    while time.monotonic() < deadline:
        if not api_ok:
            try:
                req_a = urllib.request.Request(f"{api_url}/health/live")
                is_lb_a = "127.0.0.1" in api_url or "localhost" in api_url
                opener_a = (
                    urllib.request.build_opener(urllib.request.ProxyHandler({}))
                    if is_lb_a
                    else urllib.request.build_opener()
                )
                with opener_a.open(req_a, timeout=1.5) as resp:
                    api_ok = resp.status == 200
            except Exception:
                pass
        if not ui_ok:
            try:
                req_u = urllib.request.Request(ui_url)
                is_lb_u = "127.0.0.1" in ui_url or "localhost" in ui_url
                opener_u = (
                    urllib.request.build_opener(urllib.request.ProxyHandler({}))
                    if is_lb_u
                    else urllib.request.build_opener()
                )
                with opener_u.open(req_u, timeout=1.5) as resp:
                    ui_ok = resp.status == 200
            except Exception:
                pass
        if api_ok and ui_ok:
            break
        time.sleep(0.75)

    training_started = False
    if api_ok:
        try:
            req = urllib.request.Request(
                f"{api_url}/api/v1/training/live/start",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            is_lb = "127.0.0.1" in api_url or "localhost" in api_url
            opener_t = (
                urllib.request.build_opener(urllib.request.ProxyHandler({}))
                if is_lb
                else urllib.request.build_opener()
            )
            with opener_t.open(req, timeout=4.0) as resp:
                training_started = resp.status == 200
        except Exception as exc:
            logger.debug("Live training auto-activation skipped/deferred: %s", exc)

    return {
        "api_ready": api_ok,
        "ui_ready": ui_ok,
        "live_training_activated": training_started,
        "checked_at_ist": format_ist_timestamp(datetime.now(timezone.utc)),
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="WinGo Analytics process control & kill switch")
    parser.add_argument("--stop-all", action="store_true", help="Stop GPU/ML training and standalone pollers")
    parser.add_argument("--kill-all", action="store_true", help="Kill all registered WinGo services (poller, API, UI)")
    parser.add_argument("--clear-stop", action="store_true", help="Clear stop-all sentinel before starting services")
    parser.add_argument("--wait-and-activate", action="store_true", help="Wait for API/UI startup and start live AI/GPU training")
    parser.add_argument("--status", action="store_true", help="Print registered process status as JSON")
    args = parser.parse_args(argv)

    if args.clear_stop:
        clear_stop_sentinel()
        print("Cleared WinGo stop sentinel.")
        return 0
    if args.wait_and_activate:
        print(json.dumps(wait_and_activate_services(), indent=2))
        return 0
    if args.kill_all:
        res = stop_all_processes(terminate_self=False, kill_external_services=True, kill_web_servers=True, reason="cli_kill_all")
        print(json.dumps(res, indent=2))
        return 0
    if args.stop_all:
        res = stop_all_processes(terminate_self=False, kill_external_services=True, kill_web_servers=False, reason="cli_stop_all")
        print(json.dumps(res, indent=2))
        return 0
    print(json.dumps(get_system_processes_status(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
