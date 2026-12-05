"""Component Watchdog, Bounded Retries, Circuit Breakers, and Self-Healing Modes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any, Callable, Optional

from operations.notifications import NotificationManager
from time_service.clock import format_ist_timestamp

logger = logging.getLogger(__name__)

VALID_OPERATIONAL_MODES = ("NORMAL", "DEGRADED", "READ_ONLY", "EMERGENCY_FALLBACK")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
HEARTBEAT_FILE = PROJECT_ROOT / "logs" / "heartbeat.json"


@dataclass
class ComponentState:
    component: str
    state: str = "CLOSED"  # CLOSED | OPEN | HALF_OPEN
    failures: int = 0
    max_failures: int = 3
    cooldown_seconds: float = 30.0
    stall_timeout_seconds: float = 120.0
    opened_at_mono: float = 0.0
    last_heartbeat_mono: float = 0.0
    last_success_mono: float = 0.0
    last_error: Optional[str] = None
    last_detail: Optional[str] = None
    heal_attempts: int = 0
    max_heal_attempts: int = 3
    last_heal_mono: float = 0.0

    def to_dict(self, mono_now: float) -> dict[str, Any]:
        hb_age = round(max(0.0, mono_now - self.last_heartbeat_mono), 2) if self.last_heartbeat_mono > 0 else None
        d = asdict(self)
        d["heartbeat_age_s"] = hb_age
        d["stalled"] = bool(hb_age is not None and hb_age > self.stall_timeout_seconds)
        return d


class WatchdogManager:
    """Monitors ingestion/GPU/DB/API health, enforces circuit breakers, and attempts bounded self-healing."""

    def __init__(self, notifier: Optional[NotificationManager] = None) -> None:
        self.notifier = notifier
        self._lock = threading.RLock()
        self._components: dict[str, ComponentState] = {}
        self._heal_callbacks: dict[str, Callable[[], bool]] = {}
        self._manual_mode: Optional[str] = None
        self._manual_reason: Optional[str] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    def register_component(
        self,
        component: str,
        *,
        stall_timeout_seconds: float = 120.0,
        max_failures: int = 3,
        cooldown_seconds: float = 30.0,
        max_heal_attempts: int = 3,
        heal_callback: Optional[Callable[[], bool]] = None,
    ) -> None:
        now_m = time.monotonic()
        with self._lock:
            self._components[component] = ComponentState(
                component=component,
                max_failures=max(1, int(max_failures)),
                cooldown_seconds=max(1.0, float(cooldown_seconds)),
                stall_timeout_seconds=max(1.0, float(stall_timeout_seconds)),
                max_heal_attempts=max(0, int(max_heal_attempts)),
                last_heartbeat_mono=now_m,
            )
            if heal_callback is not None:
                self._heal_callbacks[component] = heal_callback

    def heartbeat(self, component: str, *, detail: Optional[str] = None) -> None:
        now_m = time.monotonic()
        with self._lock:
            comp = self._components.get(component)
            if comp is None:
                self.register_component(component)
                comp = self._components[component]
            comp.last_heartbeat_mono = now_m
            comp.last_detail = detail
            if comp.state == "HALF_OPEN":
                comp.state = "CLOSED"
                comp.failures = 0

    def record_success(self, component: str, *, detail: Optional[str] = None) -> None:
        now_m = time.monotonic()
        with self._lock:
            comp = self._components.get(component)
            if comp is None:
                self.register_component(component)
                comp = self._components[component]
            comp.last_heartbeat_mono = now_m
            comp.last_success_mono = now_m
            comp.failures = 0
            comp.heal_attempts = 0
            comp.state = "CLOSED"
            comp.last_error = None
            comp.last_detail = detail

    def record_failure(self, component: str, error: str) -> str:
        now_m = time.monotonic()
        opened_now = False
        with self._lock:
            comp = self._components.get(component)
            if comp is None:
                self.register_component(component)
                comp = self._components[component]
            comp.failures += 1
            comp.last_error = str(error)[:300]
            if comp.failures >= comp.max_failures and comp.state != "OPEN":
                comp.state = "OPEN"
                comp.opened_at_mono = now_m
                opened_now = True
            state_out = comp.state

        if opened_now and self.notifier is not None:
            self.notifier.emit_alert(
                severity="critical",
                category="watchdog",
                title=f"Circuit breaker OPEN for '{component}'",
                message=f"Component '{component}' failed {comp.failures}x cleanly capped; last error: {comp.last_error}",
                dedup_key=f"cb_open:{component}",
            )
        return state_out

    def can_execute(self, component: str) -> bool:
        now_m = time.monotonic()
        with self._lock:
            comp = self._components.get(component)
            if comp is None:
                return True
            if comp.state == "CLOSED":
                return True
            if comp.state == "OPEN":
                if (now_m - comp.opened_at_mono) >= comp.cooldown_seconds:
                    comp.state = "HALF_OPEN"
                    return True
                return False
            return True  # HALF_OPEN probe allowed

    def set_mode(self, mode: Optional[str], *, reason: Optional[str] = None) -> str:
        with self._lock:
            if mode is None:
                self._manual_mode = None
                self._manual_reason = None
                return "AUTO"
            norm = str(mode).upper().strip()
            if norm not in VALID_OPERATIONAL_MODES:
                raise ValueError(f"Unsupported operational mode '{mode}'")
            self._manual_mode = norm
            self._manual_reason = reason
            return norm

    def evaluate_health(self, *, attempt_heal: bool = True) -> dict[str, Any]:
        now_m = time.monotonic()
        stalled_names: list[str] = []
        open_names: list[str] = []
        heal_actions: list[dict[str, Any]] = []

        with self._lock:
            comp_items = list(self._components.items())

        for name, comp in comp_items:
            age = now_m - comp.last_heartbeat_mono if comp.last_heartbeat_mono > 0 else 0.0
            is_stalled = age > comp.stall_timeout_seconds
            if is_stalled:
                stalled_names.append(name)
            if comp.state == "OPEN":
                open_names.append(name)

            if attempt_heal and (is_stalled or comp.state == "OPEN"):
                cb = self._heal_callbacks.get(name)
                with self._lock:
                    can_heal = (
                        cb is not None
                        and comp.heal_attempts < comp.max_heal_attempts
                        and (now_m - comp.last_heal_mono) >= max(2.0, min(15.0, comp.cooldown_seconds * 0.5))
                    )
                    if can_heal:
                        comp.heal_attempts += 1
                        comp.last_heal_mono = now_m
                if can_heal and cb is not None:
                    try:
                        healed = bool(cb())
                        heal_actions.append({"component": name, "healed": healed})
                        if healed:
                            self.record_success(name, detail="Auto-healed by watchdog")
                    except Exception as exc:
                        heal_actions.append({"component": name, "healed": False, "error": str(exc)[:180]})

        with self._lock:
            if self._manual_mode:
                mode = self._manual_mode
                mode_reason = self._manual_reason or "Manual override"
            elif open_names and len(open_names) >= max(1, len(self._components)):
                mode = "EMERGENCY_FALLBACK"
                mode_reason = f"All/critical components open: {', '.join(open_names)}"
            elif open_names or stalled_names:
                mode = "DEGRADED"
                mode_reason = f"Degraded components: open={open_names}, stalled={stalled_names}"
            else:
                mode = "NORMAL"
                mode_reason = "All monitored components healthy"

            components_snap = {k: v.to_dict(now_m) for k, v in self._components.items()}

        if mode != "NORMAL" and self.notifier is not None:
            self.notifier.emit_alert(
                severity="warning" if mode == "DEGRADED" else "critical",
                category="watchdog_mode",
                title=f"System operating in {mode} mode",
                message=mode_reason,
                dedup_key=f"mode:{mode}",
            )

        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "operational_mode": mode,
            "mode_reason": mode_reason,
            "open_circuits": open_names,
            "stalled_components": stalled_names,
            "heal_actions": heal_actions,
            "components": components_snap,
        }

    def start_background_monitor(self, interval_seconds: float = 15.0) -> bool:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return False
            self._stop_event.clear()
            iv = max(1.0, float(interval_seconds))

            def _loop() -> None:
                while not self._stop_event.is_set():
                    try:
                        self.evaluate_health(attempt_heal=True)
                    except Exception as exc:
                        logger.warning("Watchdog cycle failed: %s", exc)
                    if self._stop_event.wait(timeout=iv):
                        break

            self._thread = threading.Thread(target=_loop, name="WinGoWatchdog", daemon=True)
            self._thread.start()
            return True

    def stop_background_monitor(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

    def write_heartbeat_snapshot(self) -> dict[str, Any]:
        """Write atomic heartbeat file (logs/heartbeat.json) for dead-man switch inspection."""
        now_u = datetime.now(timezone.utc)
        health = self.evaluate_health(attempt_heal=False)
        payload = {
            "timestamp_utc": now_u.isoformat(),
            "timestamp_ist": format_ist_timestamp(now_u),
            "monotonic": round(time.monotonic(), 3),
            "operational_mode": health.get("operational_mode"),
            "components": health.get("components", {}),
            "threads_active": threading.active_count(),
        }
        HEARTBEAT_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = HEARTBEAT_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(HEARTBEAT_FILE)
        return payload

    @staticmethod
    def check_dead_man_switch(threshold_seconds: float = 60.0) -> dict[str, Any]:
        """Evaluate whether the system heartbeat file has stalled beyond threshold_seconds."""
        if not HEARTBEAT_FILE.exists():
            return {
                "alive": False,
                "reason": "Missing heartbeat.json file",
                "age_seconds": None,
            }
        try:
            data = json.loads(HEARTBEAT_FILE.read_text(encoding="utf-8"))
            ts_str = data.get("timestamp_utc", "")
            if ts_str.endswith("Z"):
                ts_str = ts_str[:-1] + "+00:00"
            dt = datetime.fromisoformat(ts_str)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            now_u = datetime.now(timezone.utc)
            age = max(0.0, (now_u - dt).total_seconds())
            alive = age <= threshold_seconds
            return {
                "alive": alive,
                "age_seconds": round(age, 2),
                "threshold_seconds": threshold_seconds,
                "operational_mode": data.get("operational_mode"),
                "reason": "Healthy heartbeat" if alive else f"Heartbeat stalled ({age:.1f}s > {threshold_seconds:.1f}s)",
            }
        except Exception as exc:
            return {
                "alive": False,
                "reason": f"Corrupt heartbeat file: {exc}",
                "age_seconds": None,
            }
