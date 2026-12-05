"""Background services package: live ingestion fetcher, telemetry & system monitor."""

from __future__ import annotations

from services.fetcher import WinGoDataFetcher, get_fetcher
from services.system_monitor import get_system_snapshot, record_error_event, record_inference_event

__all__ = [
    "WinGoDataFetcher",
    "get_fetcher",
    "get_system_snapshot",
    "record_error_event",
    "record_inference_event",
]
