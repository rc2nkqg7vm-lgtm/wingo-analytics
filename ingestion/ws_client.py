"""Strict-TLS WebSocket streaming ingestion client with automatic polling fallback."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import logging
import ssl
import threading
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


class WinGoWebSocketClient:
    """Optional WebSocket ingestion worker that validates TLS certificates strictly.

    When ``ws_url`` is empty or ``None`` (as with YaarWin REST-only endpoints),
    ``start()`` cleanly reports ``polling_fallback`` without failing or fabricating
    WebSocket traffic.
    """

    def __init__(
        self,
        ws_url: Optional[str] = None,
        *,
        on_message: Optional[Callable[[dict[str, Any]], None]] = None,
        reconnect_base_s: float = 2.0,
        reconnect_max_s: float = 30.0,
    ) -> None:
        self.ws_url = ws_url.strip() if ws_url else None
        self._on_message = on_message
        self._reconnect_base_s = max(0.5, float(reconnect_base_s))
        self._reconnect_max_s = max(self._reconnect_base_s, float(reconnect_max_s))
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.RLock()
        self._state: str = "unconfigured" if not self.ws_url else "stopped"
        self._messages_received: int = 0
        self._reconnect_attempts: int = 0
        self._last_error: Optional[str] = None
        self._last_message_utc: Optional[str] = None

    def start(self) -> bool:
        with self._lock:
            if not self.ws_url:
                self._state = "polling_fallback"
                return False
            if self._thread is not None and self._thread.is_alive():
                return False
            self._stop_event.clear()
            self._state = "connecting"
            self._thread = threading.Thread(
                target=self._run_loop,
                name="WinGoWebSocketClient",
                daemon=True,
            )
            self._thread.start()
            return True

    def stop(self) -> bool:
        self._stop_event.set()
        with self._lock:
            t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=3.0)
        with self._lock:
            if self._thread is t and (t is None or not t.is_alive()):
                self._thread = None
            if self.ws_url:
                self._state = "stopped"
        return True

    def _run_loop(self) -> None:
        asyncio.run(self._async_connect_loop())

    async def _async_connect_loop(self) -> None:
        delay = self._reconnect_base_s
        while not self._stop_event.is_set() and self.ws_url:
            try:
                import websockets

                ssl_ctx = ssl.create_default_context() if self.ws_url.strip().lower().startswith("wss://") else None
                async with websockets.connect(
                    self.ws_url,
                    ssl=ssl_ctx,
                    open_timeout=10,
                    ping_interval=20,
                    ping_timeout=10,
                ) as ws:
                    with self._lock:
                        self._state = "connected"
                        self._last_error = None
                    delay = self._reconnect_base_s
                    while not self._stop_event.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
                        except asyncio.TimeoutError:
                            continue
                        self._handle_raw_message(raw)
            except ImportError as exc:
                with self._lock:
                    self._last_error = str(exc)[:300]
                    self._state = "polling_fallback"
                logger.warning("WebSocket library unavailable; staying on HTTP polling fallback: %s", exc)
                break
            except Exception as exc:
                with self._lock:
                    self._reconnect_attempts += 1
                    self._last_error = str(exc)[:300]
                    self._state = "reconnecting"
                logger.warning("WebSocket disconnected (%s); falling back/retrying in %.1fs", exc, delay)
                if self._stop_event.wait(timeout=delay):
                    break
                delay = min(self._reconnect_max_s, delay * 2.0)

    def _handle_raw_message(self, raw: Any) -> None:
        try:
            if isinstance(raw, (bytes, bytearray)):
                raw_text = bytes(raw).decode("utf-8", errors="replace")
                payload = json.loads(raw_text)
            elif isinstance(raw, str):
                payload = json.loads(raw)
            else:
                payload = raw
        except Exception as exc:
            logger.debug("WebSocket JSON parse fallback: %s", exc)
            payload = {"raw": str(raw)}
        with self._lock:
            self._messages_received += 1
            self._last_message_utc = datetime.now(timezone.utc).isoformat()
        if self._on_message is not None and isinstance(payload, dict):
            try:
                self._on_message(payload)
            except Exception as cb_exc:
                logger.warning("WebSocket on_message callback error: %s", cb_exc)

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "configured": bool(self.ws_url),
                "ws_url": self.ws_url,
                "state": self._state,
                "messages_received": self._messages_received,
                "reconnect_attempts": self._reconnect_attempts,
                "last_error": self._last_error,
                "last_message_utc": self._last_message_utc,
            }
