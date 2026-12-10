"""Central authoritative UTC Time Service, clock calibration, and window slicing."""

from __future__ import annotations

from time_service.clock import (
    DEFAULT_DISPLAY_TZ,
    DEFAULT_PROVIDER_TZ,
    IST_DISPLAY_LABEL,
    TIME_WINDOWS,
    ClockCalibrationSnapshot,
    TimeService,
    TimestampEnvelope,
    build_timestamp_envelope,
    filter_frame_by_ist_window,
    filter_frame_by_time_window,
    format_frame_timestamps_ist,
    format_ist_timestamp,
    get_time_service,
    normalize_provider_timestamp_utc,
    now_ist,
    to_ist,
)

__all__ = [
    "DEFAULT_DISPLAY_TZ",
    "DEFAULT_PROVIDER_TZ",
    "IST_DISPLAY_LABEL",
    "TIME_WINDOWS",
    "ClockCalibrationSnapshot",
    "TimeService",
    "TimestampEnvelope",
    "build_timestamp_envelope",
    "filter_frame_by_ist_window",
    "filter_frame_by_time_window",
    "format_frame_timestamps_ist",
    "format_ist_timestamp",
    "get_time_service",
    "normalize_provider_timestamp_utc",
    "now_ist",
    "to_ist",
]
