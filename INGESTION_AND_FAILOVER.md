# Ingestion, Multi-Source Failover & Continuous Worker Architecture

## Core Ingestion Modules
- `ingestion/sources.py` — `SourceDescriptor`, `SourceHealth`, `build_default_source_registry`, `MultiSourceIngestionManager` (priority selection, reliability scoring, cooldown/circuit-breaker failover; cleanly returns `None` when all sources are disabled).
- `ingestion/ws_client.py` — `WinGoWebSocketClient` (case-insensitive `wss://` scheme enforcement, missing dependency stop guard, polling fallback).
- `ingestion/queue.py` — `QueuedEnvelope`, `EnqueueResult`, `PersistentBoundedQueue` (SQLite WAL bounded queue with backpressure policies, dead-letter tracking, and chunked 400-ID `IN (...)` batch `ack`/`nack`).
- `services/fetcher.py` — `WinGoDataFetcher`, `get_fetcher` singleton accessor, thread-safe draw ring buffer, YaarWin payload signing, and edge snapshot sync hooks.
- `services/edge_publisher.py` — Builds sanitized schema v1 summary payloads and pushes HMAC-SHA256 signed requests to `cloudflare/wingo-web` `/internal/publish`.
- `run_poller.py` — CLI polling runner (`--once`, `--interval`, `--mode`, `--backfill`).

## Live YaarWin Target & Protocol Pipeline
- **Configured live target:** `https://yaarwin1.com/#/saasLottery/WinGo?gameCode=WinGo_30S&lottery=WinGo` (`WinGo_30S` / 30s channel + multi-channel parameter selection).
- **TLS Verification:** All HTTP/WebSocket clients enforce `verify=True` (checked statically via AST scan in `tests/test_stage14_security_properties.py`).
- **Failover & Buffering Hierarchy:**
  1. Primary HTTP polling / WebSocket stream (`ingestion/ws_client.py`)
  2. Failover HTTP sources managed by `MultiSourceIngestionManager` (`ingestion/sources.py`) and logged to `source_registry`
  3. Bounded SQLite WAL persistent queue (`ingestion/queue.py`) buffering batches across DuckDB write contention or transient disconnects
  4. Normalization, validation, and canonical deduplication (`core/ingest.py`, `core/validation.py`, `database/repository.py`).
- **Forensic Fix F-26 (17-Digit Midnight Rollover):** 17-digit period identifiers sort cleanly across `23:59:30 -> 00:00:00` midnight rollovers (`YYYYMMDD<series><counter>`).
- **CLI Entry Points:** `run_poller.py`, `run_poller.bat`, `poller.bat`.
