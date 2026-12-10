# Time Calibration & Multi-Timezone Synchronization

## Time Service Module
- `time_service/clock.py` — `TimestampEnvelope`, `ClockCalibrationSnapshot`, `TimeService`, `normalize_provider_timestamp_utc`, `build_timestamp_envelope`, `get_time_service`, and `filter_frame_by_time_window` (`format="mixed"` ISO + epoch timestamp parsing, sorted RTT percentile statistics).
- `time_service/__init__.py` — Re-exports all public clock, timestamp normalization, and IST presentation helpers (`core/temporal.py`).

## Canonical Time Semantics (UTC Storage · IST Presentation)
- **Storage Standard:** Draw events, telemetry rows, experiments, evaluation ledger entries, parameter updates, backup manifests, and audit events are persisted in **UTC** (YaarWin `Asia/Kolkata +05:30` source timestamps converted deterministically before DB writes).
- **IST Presentation Standard (`IST (UTC+05:30)`):** UI clocks, YaarWin 30s countdowns, Next-1..Next-5 schedules, live buffers, FastAPI `/api/v1/time` & `/api/v1/forecast/live` responses, and dashboard filters render in **Indian Standard Time (`Asia/Kolkata`, `+05:30`)** via `to_ist`, `now_ist`, `format_ist_timestamp`, `format_frame_timestamps_ist`, and `filter_frame_by_ist_window`.
- **Clock Drift Tracking:** Compares HTTP header `Date` timestamps from upstream servers against local monotonic/wall clocks to compute offset (ms), bounded RTT uncertainty (ms), and clock drift (ppm) without modifying host OS time.
- **Dashboard IST Windows:** Supports `all`, `1h`, `6h`, `12h`, `24h`, `7d`, `30d`, and `custom`.
