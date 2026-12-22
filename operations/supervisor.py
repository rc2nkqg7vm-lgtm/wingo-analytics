"""WinGo Analytics Process Supervisor Daemon & Self-Healing Orchestrator.

Manages the core WinGo production services:
- FastAPI AI/GPU REST Server (port 8000)
- Streamlit Apple-Style Command Center (port 8501)
- YaarWin 30s Live Data Poller + Backfill
- Continuous AI/GPU Training Background Worker

Features:
- Clean pre-launch port freeing (8000, 8501) with zero orphaned socket locks.
- Process tracking with PID registry in logs/platform_pids.json.
- Self-healing auto-restart with exponential backoff and circuit-breaker limits.
- Rotating file logging integration via core/logging_config.py.
- Cross-platform graceful shutdown on SIGINT / SIGTERM / Kill-Switch.
- Single-pass diagnostic probe (--check) and interactive CLI status (--status).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Optional
import urllib.error
import urllib.request

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.logging_config import setup_production_logging  # noqa: E402
from operations.process_control import (  # noqa: E402
    clear_stop_sentinel,
    free_ports,
    is_pid_alive,
    is_stop_sentinel_active,
    register_process,
    terminate_pid,
    unregister_process,
    urlopen_loopback,
    write_stop_sentinel,
)
from services.edge_publisher import load_project_env_file  # noqa: E402
from time_service.clock import IST_DISPLAY_LABEL, format_ist_timestamp, now_ist  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent

logger = setup_production_logging("wingo_supervisor")

LOGS_DIR = PROJECT_ROOT / "logs"
SUPERVISOR_PID_FILE = LOGS_DIR / "supervisor.pid"
SUPERVISOR_STATUS_FILE = LOGS_DIR / "supervisor_status.json"
HEARTBEAT_FILE = LOGS_DIR / "heartbeat.json"


def _get_python_exe() -> str:
    for rel in ((".venv", "Scripts", "python.exe"), (".venv", "bin", "python")):
        cand = PROJECT_ROOT.joinpath(*rel)
        if cand.exists():
            return str(cand)
    return sys.executable


@dataclass
class ServiceSpec:
    name: str
    command: list[str]
    port: Optional[int] = None
    health_url: Optional[str] = None
    max_restarts: int = 5
    restart_window_s: float = 600.0  # 10 minutes
    delay_before_start_s: float = 0.0


@dataclass
class ServiceRuntime:
    spec: ServiceSpec
    process: Optional[subprocess.Popen] = None
    pid: Optional[int] = None
    started_at_mono: float = 0.0
    restart_timestamps: list[float] = field(default_factory=list)
    next_restart_mono: float = 0.0
    status: str = "STOPPED"  # STOPPED | STARTING | RUNNING | RESTART_PENDING | CIRCUIT_OPEN | FAILED
    last_error: Optional[str] = None
    last_health_status: Optional[str] = None


class WinGoSupervisor:
    """Enterprise Process Supervisor and Self-Healing Daemon for WinGo Analytics."""

    def __init__(
        self,
        *,
        include_ui: bool = True,
        include_api: bool = True,
        include_poller: bool = True,
        poller_mode: str = "yaarwin",
    ) -> None:
        self.include_ui = include_ui
        self.include_api = include_api
        self.include_poller = include_poller
        self.poller_mode = poller_mode
        self._stopping = False
        self._services: dict[str, ServiceRuntime] = {}
        self._last_backup_probe_mono: float = 0.0
        self._backup_thread_active: bool = False
        self._backup_lock = threading.Lock()
        self._init_service_specs()

    def _init_service_specs(self) -> None:
        py_exe = _get_python_exe()
        LOGS_DIR.mkdir(parents=True, exist_ok=True)

        if self.include_poller:
            cmd_poller = [
                py_exe,
                str(PROJECT_ROOT / "run_poller.py"),
                "--mode",
                self.poller_mode,
                "--type-id",
                "30",
                "--interval",
                "30",
                "--backfill-pages",
                "3",
            ]
            self._services["poller"] = ServiceRuntime(
                spec=ServiceSpec(
                    name="poller",
                    command=cmd_poller,
                    port=None,
                    health_url=None,
                    max_restarts=5,
                    restart_window_s=600.0,
                    delay_before_start_s=0.0,
                )
            )

        bind_host = os.environ.get("WINGO_BIND_HOST", "127.0.0.1").strip() or "127.0.0.1"
        if self.include_api:
            cmd_api = [
                py_exe,
                "-m",
                "uvicorn",
                "api.server:app",
                "--host",
                bind_host,
                "--port",
                "8000",
            ]
            self._services["api"] = ServiceRuntime(
                spec=ServiceSpec(
                    name="api",
                    command=cmd_api,
                    port=8000,
                    health_url="http://127.0.0.1:8000/health/live",
                    max_restarts=5,
                    restart_window_s=600.0,
                    delay_before_start_s=0.5,
                )
            )

        if self.include_ui:
            cmd_ui = [
                py_exe,
                "-m",
                "streamlit",
                "run",
                str(PROJECT_ROOT / "app.py"),
                "--server.address",
                bind_host,
                "--server.port",
                "8501",
                "--server.headless",
                "true",
            ]
            self._services["ui"] = ServiceRuntime(
                spec=ServiceSpec(
                    name="ui",
                    command=cmd_ui,
                    port=8501,
                    health_url="http://127.0.0.1:8501/",
                    max_restarts=5,
                    restart_window_s=600.0,
                    delay_before_start_s=1.0,
                )
            )

    def _spawn_service(self, srt: ServiceRuntime) -> bool:
        name = srt.spec.name
        stdout_path = LOGS_DIR / f"{name}_stdout.log"
        stderr_path = LOGS_DIR / f"{name}_stderr.log"

        logger.info("Spawning managed service '%s': %s", name, " ".join(srt.spec.command))
        out_fd = None
        err_fd = None
        try:
            # Open file descriptors for logging stdout/stderr
            out_fd = open(stdout_path, "a", encoding="utf-8")
            err_fd = open(stderr_path, "a", encoding="utf-8")

            # Windows CREATE_NO_WINDOW or default subprocess creation
            creationflags = 0
            if sys.platform == "win32":
                creationflags = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]

            proc = subprocess.Popen(
                srt.spec.command,
                cwd=str(PROJECT_ROOT),
                stdout=out_fd,
                stderr=err_fd,
                creationflags=creationflags,
                start_new_session=(sys.platform != "win32"),
            )

            srt.process = proc
            srt.pid = proc.pid
            srt.started_at_mono = time.monotonic()
            srt.status = "RUNNING"
            srt.last_error = None

            # Register in centralized PID registry
            register_process(name, proc.pid, metadata={"command": srt.spec.command})
            logger.info("Service '%s' spawned successfully with PID %d", name, proc.pid)
            return True
        except Exception as exc:
            srt.status = "FAILED"
            srt.last_error = str(exc)
            logger.error("Failed to spawn service '%s': %s", name, exc, exc_info=True)
            return False
        finally:
            for fd in (out_fd, err_fd):
                if fd is not None:
                    try:
                        fd.close()
                    except OSError:
                        pass

    def start_all(self) -> None:
        """Start all configured services, ensuring single supervisor instance and clean ports."""
        logger.info("Starting WinGo Supervisor daemon (PID %d)...", os.getpid())
        clear_stop_sentinel()

        # Single-instance supervisor guard: stop any pre-existing supervisor + registered workers
        if SUPERVISOR_PID_FILE.exists():
            try:
                old_pid = int(SUPERVISOR_PID_FILE.read_text(encoding="utf-8").strip())
                if old_pid and old_pid != os.getpid() and is_pid_alive(old_pid):
                    logger.warning("Terminating pre-existing supervisor PID %d before startup.", old_pid)
                    terminate_pid(old_pid)
                    time.sleep(0.5)
            except Exception:
                pass

        from operations.process_control import _read_registry

        for role, info in _read_registry().items():
            old_role_pid = int(info.get("pid", 0) or 0)
            if old_role_pid and old_role_pid != os.getpid() and is_pid_alive(old_role_pid):
                logger.info("Cleaning pre-existing '%s' PID %d before startup.", role, old_role_pid)
                terminate_pid(old_role_pid)
                unregister_process(role, pid=old_role_pid)

        # Write supervisor PID atomically
        tmp_pid = SUPERVISOR_PID_FILE.with_name(f"{SUPERVISOR_PID_FILE.name}.{os.getpid()}.tmp")
        tmp_pid.write_text(str(os.getpid()), encoding="utf-8")
        tmp_pid.replace(SUPERVISOR_PID_FILE)

        # Collect ports to free
        ports_to_free = tuple(
            srt.spec.port for srt in self._services.values() if srt.spec.port is not None
        )
        if ports_to_free:
            freed = free_ports(ports_to_free)
            if freed:
                logger.info("Cleaned orphaned processes on ports %s: PIDs %s", ports_to_free, freed)

        for name, srt in self._services.items():
            if srt.spec.delay_before_start_s > 0:
                time.sleep(srt.spec.delay_before_start_s)
            self._spawn_service(srt)

        self._save_status_snapshot()
        logger.info("All configured services spawned. Entering monitoring loop.")

    def stop_all(self, reason: str = "supervisor_shutdown") -> None:
        """Gracefully terminate all managed child processes."""
        if self._stopping:
            return
        self._stopping = True
        logger.info("Supervisor shutting down all managed services (reason: %s)...", reason)
        write_stop_sentinel(reason)

        for name, srt in self._services.items():
            if srt.process is not None and srt.pid is not None:
                logger.info("Terminating service '%s' (PID %d)...", name, srt.pid)
                try:
                    terminate_pid(srt.pid)
                except Exception as exc:
                    logger.warning("Error terminating PID %d: %s", srt.pid, exc)

                try:
                    srt.process.wait(timeout=3.0)
                except Exception:
                    try:
                        srt.process.poll()
                    except Exception:
                        pass

                unregister_process(name, pid=srt.pid)
                srt.status = "STOPPED"
                srt.process = None

        # Clean supervisor PID file
        try:
            if SUPERVISOR_PID_FILE.exists():
                SUPERVISOR_PID_FILE.unlink()
        except OSError:
            pass

        self._save_status_snapshot()
        logger.info("All managed services cleanly terminated.")

    def _check_and_heal_service(self, name: str, srt: ServiceRuntime) -> None:
        if self._stopping:
            return

        now_m = time.monotonic()
        proc = srt.process

        # 1. Check if process is still alive
        is_alive = False
        exit_code: Optional[int] = None
        if proc is not None:
            exit_code = proc.poll()
            is_alive = exit_code is None and (srt.pid is None or is_pid_alive(srt.pid))

        if not is_alive:
            if srt.status == "RUNNING":
                logger.warning(
                    "Service '%s' (PID %s) unexpectedly died with exit code %s",
                    name,
                    srt.pid,
                    exit_code,
                )

            # Purge timestamps outside the restart window
            srt.restart_timestamps = [
                ts for ts in srt.restart_timestamps if now_m - ts < srt.spec.restart_window_s
            ]

            if len(srt.restart_timestamps) >= srt.spec.max_restarts:
                srt.status = "CIRCUIT_OPEN"
                srt.last_error = f"Exceeded {srt.spec.max_restarts} restarts in {srt.spec.restart_window_s:.0f}s"
                logger.critical(
                    "Circuit breaker OPEN for '%s': max restart attempts exceeded.", name
                )
                return

            # Compute exponential backoff: 2^restarts seconds (capped at 30s) without blocking check_all()
            restarts_in_window = len(srt.restart_timestamps)
            backoff_s = min(30.0, 2.0 ** min(restarts_in_window, 5))
            if srt.next_restart_mono <= 0.0:
                srt.next_restart_mono = now_m + backoff_s
                srt.status = "RESTART_PENDING"
                logger.info(
                    "Scheduling auto-heal for '%s' in %.1fs (attempt %d/%d)...",
                    name,
                    backoff_s,
                    restarts_in_window + 1,
                    srt.spec.max_restarts,
                )
                return
            if now_m < srt.next_restart_mono:
                return
            srt.next_restart_mono = 0.0

            # Free port if associated with service
            if srt.spec.port is not None:
                free_ports((srt.spec.port,))

            srt.restart_timestamps.append(time.monotonic())
            success = self._spawn_service(srt)
            if not success:
                logger.error("Auto-heal restart failed for service '%s'", name)
            return

        # 2. Check HTTP health probe if configured
        if srt.spec.health_url:
            try:
                req = urllib.request.Request(
                    srt.spec.health_url,
                    headers={"User-Agent": "WinGo-Supervisor/1.0"},
                )
                with urlopen_loopback(req, timeout=2.5) as resp:
                    if resp.status == 200:
                        srt.last_health_status = "HEALTHY"
                    else:
                        srt.last_health_status = f"HTTP_{resp.status}"
            except Exception as exc:
                srt.last_health_status = f"PROBE_FAILED: {str(exc)[:60]}"

    def check_all(self) -> None:
        """Run single supervision cycle across all services."""
        if is_stop_sentinel_active():
            logger.info("Stop sentinel is active; skipping restart cycle.")
            return

        for name, srt in self._services.items():
            self._check_and_heal_service(name, srt)

        self._save_status_snapshot()

    def maybe_run_scheduled_backup(
        self,
        *,
        interval_seconds: float = 86400.0,
        keep_count: int = 7,
        db_path: Optional[Path] = None,
        backup_root: Optional[Path] = None,
        verify_restore: bool = True,
    ) -> Optional[dict[str, Any]]:
        """Run a daily checksummed DuckDB backup + DR verification when due."""
        from operations.backup_dr import BackupDRManager

        mgr = BackupDRManager(db_path=db_path, backup_root=backup_root)
        if not mgr.db_path.exists():
            return None
        mgr.backup_root.mkdir(parents=True, exist_ok=True)
        now_s = time.time()
        latest_mtime = 0.0
        for snap_dir in mgr.backup_root.glob("bkp_*"):
            if snap_dir.is_dir() and (snap_dir / "manifest.json").exists():
                latest_mtime = max(latest_mtime, snap_dir.stat().st_mtime)
        if latest_mtime > 0 and (now_s - latest_mtime) < float(interval_seconds):
            return None
        manifest = mgr.create_backup(
            notes="scheduled_24h_supervisor",
            auto_prune=True,
            max_snapshots=keep_count,
        )
        verify_res: Optional[dict[str, Any]] = None
        if verify_restore:
            verify_res = mgr.verify_restore_integrity(manifest["backup_id"])
            if not verify_res.get("verified"):
                logger.warning("Scheduled backup verification issue: %s", verify_res)
        logger.info(
            "Scheduled DR backup created: %s (records=%s verified=%s)",
            manifest.get("backup_id"),
            manifest.get("records_count"),
            bool(verify_res and verify_res.get("verified")),
        )
        return {"manifest": manifest, "verification": verify_res}

    def _trigger_scheduled_backup_async(self) -> None:
        now_m = time.monotonic()
        with self._backup_lock:
            if self._backup_thread_active or (now_m - self._last_backup_probe_mono) < 300.0:
                return
            self._last_backup_probe_mono = now_m
            self._backup_thread_active = True

        def _worker() -> None:
            try:
                self.maybe_run_scheduled_backup()
            except Exception as exc:
                logger.warning("Scheduled DR backup skipped due to error: %s", exc)
            finally:
                with self._backup_lock:
                    self._backup_thread_active = False

        threading.Thread(target=_worker, name="WinGoScheduledBackup", daemon=True).start()

    def _save_status_snapshot(self) -> None:
        try:
            snapshot = self.get_status()
            tmp_path = SUPERVISOR_STATUS_FILE.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
            tmp_path.replace(SUPERVISOR_STATUS_FILE)

            # Keep watchdog heartbeat file synchronized with supervisor state
            now_u = datetime.now(timezone.utc)
            hb_payload = {
                "timestamp_utc": now_u.isoformat(),
                "timestamp_ist": format_ist_timestamp(now_u),
                "monotonic": round(time.monotonic(), 3),
                "operational_mode": (
                    "DEGRADED"
                    if any(s.status in {"CIRCUIT_OPEN", "FAILED", "DEAD"} for s in self._services.values())
                    else "NORMAL"
                ),
                "components": {name: srt.status for name, srt in self._services.items()},
                "threads_active": len(self._services),
            }
            hb_tmp = HEARTBEAT_FILE.with_suffix(".tmp")
            hb_tmp.write_text(json.dumps(hb_payload, indent=2), encoding="utf-8")
            hb_tmp.replace(HEARTBEAT_FILE)
        except Exception as exc:
            logger.debug("Failed to write supervisor status snapshot: %s", exc)

    def get_status(self) -> dict[str, Any]:
        """Return structured runtime status of supervisor and all managed services."""
        now_dt = now_ist()
        services_data: dict[str, Any] = {}

        for name, srt in self._services.items():
            pid = srt.pid
            alive = is_pid_alive(pid) if pid else False
            services_data[name] = {
                "name": name,
                "pid": pid,
                "alive": alive,
                "status": srt.status if alive else ("STOPPED" if srt.status == "STOPPED" else "DEAD"),
                "port": srt.spec.port,
                "health_status": srt.last_health_status,
                "restarts_recent": len(srt.restart_timestamps),
                "last_error": srt.last_error,
            }

        return {
            "supervisor_pid": os.getpid(),
            "timestamp_ist": format_ist_timestamp(now_dt),
            "timezone": IST_DISPLAY_LABEL,
            "stop_sentinel_active": is_stop_sentinel_active(),
            "services": services_data,
        }

    def run_forever(self, loop_interval_s: float = 5.0) -> None:
        """Run continuous monitoring loop until SIGINT/SIGTERM or stop signal."""
        import threading

        self.start_all()
        stop_evt = threading.Event()
        sig_reason: list[str] = []

        def _handle_signal(signum: int, _frame: Any) -> None:
            sig_name = signal.Signals(signum).name
            if not sig_reason:
                sig_reason.append(f"signal_{sig_name}")
            self._stopping = True
            stop_evt.set()

        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, _handle_signal)

        logger.info("WinGo Supervisor running. Press Ctrl+C to stop all services.")
        try:
            while not self._stopping and not stop_evt.is_set():
                self.check_all()
                self._trigger_scheduled_backup_async()
                stop_evt.wait(timeout=loop_interval_s)
        except KeyboardInterrupt:
            sig_reason.append("keyboard_interrupt")
        finally:
            self.stop_all(reason=sig_reason[0] if sig_reason else "supervisor_exit")


def main() -> int:
    load_project_env_file()
    parser = argparse.ArgumentParser(description="WinGo Production Process Supervisor")
    parser.add_argument("--start", action="store_true", help="Start supervisor in foreground")
    parser.add_argument("--stop", action="store_true", help="Stop all supervisor-managed services")
    parser.add_argument("--status", action="store_true", help="Display status of managed services")
    parser.add_argument("--check", action="store_true", help="Run a single supervision check")
    parser.add_argument(
        "--ui-only", action="store_true", help="Manage only the Streamlit UI service"
    )
    args = parser.parse_args()

    include_api = not args.ui_only
    include_poller = not args.ui_only

    if args.stop:
        from operations.process_control import stop_all_processes

        if SUPERVISOR_PID_FILE.exists():
            try:
                old_pid = int(SUPERVISOR_PID_FILE.read_text(encoding="utf-8").strip())
                if old_pid and old_pid != os.getpid() and is_pid_alive(old_pid):
                    terminate_pid(old_pid)
            except Exception:
                pass
            try:
                SUPERVISOR_PID_FILE.unlink()
            except OSError:
                pass
        stop_all_processes(
            terminate_self=False,
            kill_external_services=True,
            kill_web_servers=True,
            reason="cli_stop_command",
        )
        free_ports((8000, 8501))
        print("[OK] All WinGo services stopped.")
        return 0

    if args.status:
        if SUPERVISOR_STATUS_FILE.exists():
            try:
                data = json.loads(SUPERVISOR_STATUS_FILE.read_text(encoding="utf-8"))
                print(json.dumps(data, indent=2))
                return 0
            except Exception:
                pass
        sup = WinGoSupervisor(include_ui=True, include_api=include_api, include_poller=include_poller)
        print(json.dumps(sup.get_status(), indent=2))
        return 0

    if args.check:
        sup = WinGoSupervisor(include_ui=True, include_api=include_api, include_poller=include_poller)
        sup.check_all()
        print(json.dumps(sup.get_status(), indent=2))
        return 0

    # Default action: start supervisor
    sup = WinGoSupervisor(
        include_ui=True,
        include_api=include_api,
        include_poller=include_poller,
    )
    sup.run_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
