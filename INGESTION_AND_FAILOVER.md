# Ingestion, Multi-Source Failover & Continuous Worker Architecture

## Core Ingestion Modules
### `ingestion/sources.py` (308 lines)
- Class `SourceDescriptor` (L13): `to_dict`
- Class `SourceHealth` (L34): `reliability_score`, `to_dict`
- Class `MultiSourceIngestionManager` (L134): `__init__`, `register_source`, `set_source_enabled`, `_pick_best_source_locked`, `get_active_source`, `get_candidate_chain`, `record_success`, `record_failure`, `record_conflict`, `_record_failover_locked`, `get_status`
- Top-level functions: `build_default_source_registry` (L67)
### `ingestion/ws_client.py` (131 lines)
- Class `WinGoWebSocketClient` (L16): `__init__`, `start`, `stop`, `_run_loop`, `_async_connect_loop`, `_handle_raw_message`, `get_status`
### `ingestion/queue.py` (361 lines)
- Class `QueuedEnvelope` (L25)
- Class `EnqueueResult` (L36): `to_dict`
- Class `PersistentBoundedQueue` (L47): `__init__`, `_connect`, `_init_db`, `_prune_expired_locked`, `enqueue`, `dequeue_batch`, `ack`, `nack`, `get_metrics`, `list_dead_letters`
### `services/fetcher.py` (1077 lines)
- Class `WinGoDataFetcher` (L85): `__init__`, `start`, `stop`, `pause`, `resume`, `reconnect`, `is_running`, `is_paused`, `_compute_next_delay`, `_worker_loop`, `_handle_ws_payload`, `drain_persistent_queue`
- Top-level functions: `_sign_yaarwin_payload` (L78), `get_fetcher` (L1067)
### `run_poller.py` (102 lines)
- Top-level functions: `setup_logger` (L28), `main` (L43)

## Live YaarWin Target & Protocol Pipeline
- **Configured live target:** `https://yaarwin1.com/#/saasLottery/WinGo?gameCode=WinGo_30S&lottery=WinGo` (`WinGo_30S` / 30s channel + multi-channel parameter selection).
- **TLS Verification:** All HTTP/WebSocket clients enforce `verify=True` (verified statically via AST scan in `tests/test_stage14_security_properties.py`).
- **Failover & Buffering Hierarchy (`MultiSourceIngestionManager` & `PersistentBoundedQueue`):**
  1. Primary HTTP polling / WebSocket stream (`ingestion/ws_client.py`)
  2. Secondary failover HTTP source(s) managed by `MultiSourceIngestionManager` (`ingestion/sources.py`) and logged to `source_registry`
  3. Bounded SQLite WAL persistent queue (`ingestion/queue.py`, `data/database/.wingo_ingestion_queue.sqlite`) buffering ingested batches across DuckDB write contention and process restarts so no finalized round record is lost
  4. Normalization, validation, and canonical deduplication (`core/ingest.py`, `core/validation.py`, `database/repository.py`).
- **Forensic Fix F-26 (17-Digit Midnight Rollover):** 17-digit period identifiers sort cleanly across `23:59:30 -> 00:00:00` midnight rollover without numeric truncation or ordering inversion.
- **CLI Entry Points:** `run_poller.py`, `run_poller.bat`, `poller.bat`.
