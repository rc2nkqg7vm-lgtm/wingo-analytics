"""Multi-source ingestion, persistent bounded queueing, and TLS WebSocket adapter."""

from __future__ import annotations

from ingestion.queue import EnqueueResult, PersistentBoundedQueue, QueuedEnvelope
from ingestion.sources import (
    MultiSourceIngestionManager,
    SourceDescriptor,
    SourceHealth,
    build_default_source_registry,
)
from ingestion.ws_client import WinGoWebSocketClient

__all__ = [
    "EnqueueResult",
    "MultiSourceIngestionManager",
    "PersistentBoundedQueue",
    "QueuedEnvelope",
    "SourceDescriptor",
    "SourceHealth",
    "WinGoWebSocketClient",
    "build_default_source_registry",
]
