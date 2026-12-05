# Time Calibration & Multi-Timezone Synchronization

## Time Service Module
### `time_service/clock.py` (345 lines)
- Class `TimestampEnvelope` (L38): `to_dict`
- Class `ClockCalibrationSnapshot` (L53): `is_drifted`, `to_dict`
- Class `TimeService` (L166): `__init__`, `utc_now`, `record_server_sample`, `get_snapshot`
- Top-level functions: `_parse_tz` (L76), `normalize_provider_timestamp_utc` (L93), `build_timestamp_envelope` (L138), `get_time_service` (L251), `filter_frame_by_time_window` (L259)
### `time_service/__init__.py` (27 lines)

## Canonical Time Semantics (UTC Storage · IST Presentation)
- **Storage Standard:** Every draw event, telemetry row, experiment, evaluation ledger row, parameter update, backup manifest, and audit event is persisted in **UTC** (`Asia/Kolkata +05:30` source timestamps converted deterministically to `UTC` prior to persistence).
- **IST Presentation Standard (`IST (UTC+05:30)`):** All UI clocks, synchronized YaarWin 30s countdowns, Next-1 & Next-5 schedule tables, live buffers, FastAPI `/api/v1/time` & `/api/v1/forecast/live` responses, and dashboard windows render in **Indian Standard Time (`Asia/Kolkata`, `+05:30`)** via `to_ist`, `now_ist`, `format_ist_timestamp`, `format_frame_timestamps_ist`, and `filter_frame_by_ist_window`.
- **Dual Input Safety (`_to_utc_ts` / `to_ist`):** Hardened to accept both numeric epoch timestamps and ISO-8601 strings cleanly.
- **Clock Drift Tracking:** Compares HTTP-calibrated YaarWin references against local clocks to measure skew and sync live countdowns without altering host OS time.
- **Dashboard IST Time Window (`app.py`):** Supports `all`, `1h`, `6h`, `12h`, `24h`, `7d`, `30d`, and `custom` verified IST windows.
