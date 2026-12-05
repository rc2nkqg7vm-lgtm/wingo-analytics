"""Central authoritative UTC Time Service, clock calibration, and window slicing."""

from __future__ import annotations

from time_service.clock import (
    DEFAULT_PROVIDER_TZ,
    TIME_WINDOWS,
    ClockCalibrationSnapshot,
    TimeService,
    TimestampEnvelope,
    build_timestamp_envelope,
    filter_frame_by_time_window,
    get_time_service,
    normalize_provider_timestamp_utc,
)

__all__ = [
    "DEFAULT_PROVIDER_TZ",
    "TIME_WINDOWS",
    "ClockCalibrationSnapshot",
    "TimeService",
    "TimestampEnvelope",
    "build_timestamp_envelope",
    "filter_frame_by_time_window",
    "get_time_service",
    "normalize_provider_timestamp_utc",
]
