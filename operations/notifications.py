"""Alerting & Notification Engine with Deduplication, Cooldowns, Escalation & Acknowledgments."""

from __future__ import annotations

import ipaddress
import json
import logging
from pathlib import Path
import ssl
import threading
import time
from typing import Any, Callable, Optional
from urllib.parse import urlsplit
import urllib.request
import uuid

import pandas as pd

from database.connection import get_db_path, scoped_connection
from database.schema import initialize_schema

logger = logging.getLogger(__name__)


def validate_external_url(url: str, *, allow_localhost: bool = False) -> bool:
    """Validate HTTP(S) target URLs, blocking metadata/private IPs and localhost prefix tricks."""
    raw = str(url or "").strip()
    if not raw or any(ch.isspace() for ch in raw):
        return False
    try:
        from core.rust_accel import HAS_WINGO_RUST, wingo_rs

        if HAS_WINGO_RUST and wingo_rs is not None and hasattr(wingo_rs, "validate_external_url_py"):
            return bool(wingo_rs.validate_external_url_py(raw, allow_localhost))
    except Exception:
        pass
    try:
        parsed = urlsplit(raw)
    except ValueError:
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False
    if host in {"localhost", "127.0.0.1", "::1"}:
        if not allow_localhost:
            return False
        return scheme in {"http", "https"}
    if scheme != "https":
        return False
    cgnat = ipaddress.ip_network("100.64.0.0/10")
    try:
        ip = ipaddress.ip_address(host)
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or (ip.version == 4 and ip in cgnat)
        ):
            return False
    except ValueError:
        # Hostname rather than literal IP; check single-label internal host aliases & numeric tricks
        if "." not in host and not allow_localhost:
            return False
        if host.startswith("0x") or all(part.isdigit() for part in host.split(".")):
            return False
    return True


class NotificationManager:
    """Dispatches deduplicated alerts to DuckDB in-app history and optional HTTPS webhooks."""

    def __init__(
        self,
        db_path: Optional[str | Path] = None,
        *,
        cooldown_seconds: float = 120.0,
        webhook_url: Optional[str] = None,
    ) -> None:
        self.db_path = Path(db_path).resolve() if db_path is not None else get_db_path()
        self.cooldown_seconds = max(1.0, float(cooldown_seconds))
        self.webhook_url = webhook_url.strip() if webhook_url else None
        self._lock = threading.RLock()
        self._dedup_state: dict[str, tuple[float, int]] = {}  # dedup_key -> (last_mono, hit_count)
        self._callbacks: list[Callable[[dict[str, Any]], None]] = []

    def add_callback(self, fn: Callable[[dict[str, Any]], None]) -> None:
        with self._lock:
            self._callbacks.append(fn)

    def emit_alert(
        self,
        *,
        severity: str,  # "info" | "warning" | "critical"
        category: str,
        title: str,
        message: str,
        dedup_key: Optional[str] = None,
    ) -> dict[str, Any]:
        dkey = dedup_key or f"{category}:{title}"
        now_m = time.monotonic()
        with self._lock:
            prev_mono, prev_hits = self._dedup_state.get(dkey, (0.0, 0))
            if prev_hits > 0 and (now_m - prev_mono) < self.cooldown_seconds:
                return {"suppressed": True, "dedup_key": dkey, "cooldown_seconds": self.cooldown_seconds}
            hits = prev_hits + 1
            self._dedup_state[dkey] = (now_m, hits)
            escalation = 1 if hits == 1 else (2 if hits < 4 else 3)

        aid = f"alt_{uuid.uuid4().hex[:10]}"
        with scoped_connection(self.db_path, read_only=False, timeout=8.0) as conn:
            initialize_schema(conn)
            conn.execute(
                """
                INSERT INTO alert_history (alert_id, severity, category, title, message, dedup_key, escalation_level)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [aid, severity, category, title[:200], message[:1000], dkey, escalation],
            )

        payload = {
            "alert_id": aid,
            "severity": severity,
            "category": category,
            "title": title,
            "message": message,
            "dedup_key": dkey,
            "escalation_level": escalation,
            "suppressed": False,
        }
        for cb in list(self._callbacks):
            try:
                cb(payload)
            except Exception:
                pass
        if self.webhook_url and validate_external_url(self.webhook_url, allow_localhost=True):
            self._send_webhook(payload)
        return payload

    def _send_webhook(self, payload: dict[str, Any]) -> None:
        try:
            body = json.dumps(payload, default=str).encode("utf-8")
            req = urllib.request.Request(
                str(self.webhook_url),
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=4.0, context=ssl.create_default_context()):
                pass
        except Exception as exc:
            logger.warning("Alert webhook delivery notice: %s", exc)

    def acknowledge_alert(self, alert_id: str, *, actor: str = "operator") -> bool:
        if not self.db_path.exists():
            return False
        with scoped_connection(self.db_path, read_only=False, timeout=5.0) as conn:
            rows = conn.execute("SELECT alert_id FROM alert_history WHERE alert_id = ?", [alert_id]).fetchall()
            row = rows[0] if rows else None
            if not row:
                return False
            conn.execute(
                "UPDATE alert_history SET acknowledged = TRUE, acknowledged_by = ?, acknowledged_at = current_timestamp WHERE alert_id = ?",
                [actor, alert_id],
            )
            return True

    def list_alerts(self, *, unacknowledged_only: bool = False, limit: int = 50) -> pd.DataFrame:
        if not self.db_path.exists():
            return pd.DataFrame()
        where = " WHERE acknowledged = FALSE" if unacknowledged_only else ""
        with scoped_connection(self.db_path, read_only=True, timeout=5.0) as conn:
            return conn.execute(
                f"SELECT * FROM alert_history{where} ORDER BY created_at DESC LIMIT ?",
                [max(1, int(limit))],
            ).fetchdf()
