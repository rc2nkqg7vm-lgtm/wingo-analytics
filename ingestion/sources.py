"""Multi-source ingestion registry, health telemetry, automatic failover, and reconciliation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import threading
import time
from typing import Any, Optional


@dataclass(frozen=True)
class SourceDescriptor:
    """Configuration for an authorized WinGo data source."""

    source_id: str
    label: str
    source_type: str  # "yaarwin", "http", "websocket", "replay", "simulation"
    priority: int
    channel_id: str
    endpoint_url: Optional[str] = None
    ws_url: Optional[str] = None
    type_id: int = 30
    verify_tls: bool = True  # Must remain True for all TLS endpoints
    enabled: bool = True
    timeout_s: float = 8.0
    role: str = "primary"  # "primary", "secondary", "fallback"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SourceHealth:
    """Mutable health & reliability metrics per source."""

    source_id: str
    state: str = "STANDBY"  # "HEALTHY", "DEGRADED", "CIRCUIT_OPEN", "STANDBY"
    success_count: int = 0
    failure_count: int = 0
    consecutive_failures: int = 0
    last_latency_ms: float = 0.0
    avg_latency_ms: float = 0.0
    last_success_utc: Optional[str] = None
    last_error_utc: Optional[str] = None
    last_error: Optional[str] = None
    circuit_open_until_mono: float = 0.0
    freshness_seconds: Optional[float] = None
    reconciled_records: int = 0
    conflict_count: int = 0

    @property
    def reliability_score(self) -> float:
        total = self.success_count + self.failure_count
        if total == 0:
            return 1.0
        base = self.success_count / float(total)
        penalty = min(0.5, 0.1 * self.consecutive_failures)
        return round(max(0.0, base - penalty), 4)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["reliability_score"] = self.reliability_score
        return d


def build_default_source_registry(
    *,
    yaarwin_type_id: int = 30,
    custom_http_url: Optional[str] = None,
    ws_url: Optional[str] = None,
    include_simulation_fallback: bool = False,
) -> list[SourceDescriptor]:
    """Build default priority-ordered source registry (YaarWin primary + secondary + replay fallback)."""
    channel_map = {30: "wingo_30s", 1: "wingo_1m", 2: "wingo_3m", 3: "wingo_5m"}
    primary_ch = channel_map.get(int(yaarwin_type_id), f"wingo_t{yaarwin_type_id}")
    sources = [
        SourceDescriptor(
            source_id="yaarwin_primary",
            label=f"YaarWin API Primary ({primary_ch})",
            source_type="yaarwin",
            priority=1,
            channel_id=primary_ch,
            endpoint_url="https://api.yaarwapi62in.com/api/webapi/GetNoaverageEmerdList",
            ws_url=ws_url,
            type_id=int(yaarwin_type_id),
            verify_tls=True,
            enabled=True,
            role="primary",
        ),
        SourceDescriptor(
            source_id="yaarwin_secondary_mirror",
            label="YaarWin Official Web API Secondary",
            source_type="yaarwin",
            priority=2,
            channel_id=primary_ch,
            endpoint_url="https://api.yaarwapi62in.com/api/webapi/GetNoaverageEmerdList",
            ws_url=None,
            type_id=int(yaarwin_type_id),
            verify_tls=True,
            enabled=True,
            role="secondary",
        ),
    ]
    if custom_http_url:
        sources.append(
            SourceDescriptor(
                source_id="custom_http_authorized",
                label="Authorized Custom HTTP Feed",
                source_type="http",
                priority=3,
                channel_id=primary_ch,
                endpoint_url=custom_http_url,
                verify_tls=True,
                enabled=True,
                role="secondary",
            )
        )
    if include_simulation_fallback:
        sources.append(
            SourceDescriptor(
                source_id="offline_replay_fallback",
                label="Deterministic Simulation Fallback (Test Only)",
                source_type="simulation",
                priority=99,
                channel_id="simulation_fallback",
                endpoint_url=None,
                verify_tls=True,
                enabled=False,
                role="fallback",
            )
        )
    return sources


class MultiSourceIngestionManager:
    """Tracks health across multiple sources, performs automatic failover/failback, and logs failovers."""

    def __init__(
        self,
        sources: Optional[list[SourceDescriptor]] = None,
        *,
        failure_threshold: int = 3,
        circuit_cooldown_s: float = 45.0,
    ) -> None:
        self._lock = threading.RLock()
        self._failure_threshold = max(1, int(failure_threshold))
        self._circuit_cooldown_s = max(5.0, float(circuit_cooldown_s))
        self._sources: dict[str, SourceDescriptor] = {}
        self._health: dict[str, SourceHealth] = {}
        self._active_source_id: Optional[str] = None
        self._failover_events: list[dict[str, Any]] = []

        for src in sources or build_default_source_registry():
            self.register_source(src)

    def register_source(self, source: SourceDescriptor) -> None:
        if source.verify_tls is False:
            raise ValueError(f"Insecure TLS (verify_tls=False) is prohibited for source '{source.source_id}'.")
        with self._lock:
            self._sources[source.source_id] = source
            self._health.setdefault(source.source_id, SourceHealth(source_id=source.source_id))
            if self._active_source_id is None and source.enabled:
                self._active_source_id = self._pick_best_source_locked()

    def set_source_enabled(self, source_id: str, enabled: bool) -> bool:
        with self._lock:
            src = self._sources.get(source_id)
            if src is None:
                return False
            self._sources[source_id] = SourceDescriptor(
                **{**src.to_dict(), "enabled": bool(enabled)}
            )
            self._active_source_id = self._pick_best_source_locked()
            return True

    def _pick_best_source_locked(self, now_mono: Optional[float] = None) -> Optional[str]:
        now_m = time.monotonic() if now_mono is None else now_mono
        ordered = sorted(
            (s for s in self._sources.values() if s.enabled),
            key=lambda s: (s.priority, s.source_id),
        )
        if not ordered:
            return None
        for src in ordered:
            h = self._health[src.source_id]
            if h.circuit_open_until_mono <= now_m:
                return src.source_id
        # If every source circuit is open, select the one whose cooldown expires soonest
        soonest = min(
            ordered,
            key=lambda s: (self._health[s.source_id].circuit_open_until_mono, s.priority, s.source_id),
        )
        return soonest.source_id

    def get_active_source(self) -> Optional[SourceDescriptor]:
        with self._lock:
            best = self._pick_best_source_locked()
            if best is None:
                self._active_source_id = None
                return None
            if best != self._active_source_id:
                prev = self._active_source_id
                self._active_source_id = best
                self._record_failover_locked(prev, best, reason="circuit_failover_or_primary_recovery")
            return self._sources.get(self._active_source_id) if self._active_source_id else None

    def get_candidate_chain(self, *, allow_fallback: bool = True) -> list[SourceDescriptor]:
        """Return ordered candidate sources for a fetch attempt with circuit-open sources last."""
        now_m = time.monotonic()
        with self._lock:
            enabled = [
                s
                for s in self._sources.values()
                if s.enabled and (allow_fallback or s.role != "fallback")
            ]
            healthy = [
                s for s in enabled if self._health[s.source_id].circuit_open_until_mono <= now_m
            ]
            cooled = [
                s for s in enabled if self._health[s.source_id].circuit_open_until_mono > now_m
            ]
            healthy.sort(key=lambda s: (s.priority, s.source_id))
            cooled.sort(key=lambda s: (self._health[s.source_id].circuit_open_until_mono, s.priority))
            return healthy + cooled

    def record_success(self, source_id: str, *, latency_ms: float, records_count: int = 0) -> None:
        now_utc = datetime.now(timezone.utc).isoformat()
        with self._lock:
            h = self._health.get(source_id)
            if h is None:
                return
            h.success_count += 1
            h.consecutive_failures = 0
            h.state = "HEALTHY"
            h.last_latency_ms = round(max(0.0, float(latency_ms)), 2)
            if h.avg_latency_ms <= 0:
                h.avg_latency_ms = h.last_latency_ms
            else:
                h.avg_latency_ms = round(0.8 * h.avg_latency_ms + 0.2 * h.last_latency_ms, 2)
            h.last_success_utc = now_utc
            h.circuit_open_until_mono = 0.0
            h.reconciled_records += max(0, int(records_count))

            best = self._pick_best_source_locked()
            if best and best != self._active_source_id:
                prev = self._active_source_id
                self._active_source_id = best
                self._record_failover_locked(prev, best, reason="primary_recovered")

    def record_failure(self, source_id: str, *, error: str) -> Optional[SourceDescriptor]:
        now_utc = datetime.now(timezone.utc).isoformat()
        now_m = time.monotonic()
        with self._lock:
            h = self._health.get(source_id)
            if h is None:
                return self.get_active_source()
            h.failure_count += 1
            h.consecutive_failures += 1
            h.last_error = str(error)[:300]
            h.last_error_utc = now_utc
            if h.consecutive_failures >= self._failure_threshold:
                h.state = "CIRCUIT_OPEN"
                h.circuit_open_until_mono = now_m + self._circuit_cooldown_s
            else:
                h.state = "DEGRADED"

            best = self._pick_best_source_locked(now_m)
            if best != self._active_source_id:
                prev = self._active_source_id
                self._active_source_id = best
                self._record_failover_locked(
                    prev,
                    best,
                    reason=f"consecutive_failures={h.consecutive_failures}: {h.last_error}",
                )
            return self._sources.get(self._active_source_id) if self._active_source_id else None

    def record_conflict(self, source_id: str) -> None:
        with self._lock:
            if source_id in self._health:
                self._health[source_id].conflict_count += 1

    def _record_failover_locked(
        self,
        from_source: Optional[str],
        to_source: Optional[str],
        *,
        reason: str,
    ) -> None:
        self._failover_events.append(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "from_source": from_source,
                "to_source": to_source,
                "reason": reason[:300],
            }
        )
        if len(self._failover_events) > 200:
            self._failover_events = self._failover_events[-200:]

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            now_utc = datetime.now(timezone.utc)
            items = []
            for sid, src in sorted(self._sources.items(), key=lambda kv: (kv[1].priority, kv[0])):
                h = self._health[sid]
                if h.last_success_utc:
                    try:
                        age_s = (now_utc - datetime.fromisoformat(h.last_success_utc)).total_seconds()
                        h.freshness_seconds = round(max(0.0, age_s), 2)
                    except ValueError:
                        pass
                items.append({**src.to_dict(), **h.to_dict()})
            return {
                "active_source_id": self._active_source_id,
                "sources": items,
                "recent_failovers": list(self._failover_events[-20:]),
            }
