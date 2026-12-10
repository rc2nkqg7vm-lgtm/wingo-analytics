"""Authoritative UTC Time Service, RTT/drift tracking, timezone normalization, and window validation.

Addresses F-26 / Section 21 / Section 28 requirements:
- Separates provider event time, remote server time, local receipt time, ingestion time,
  processing time, and evaluation time (all ISO-8601 UTC).
- Normalizes YaarWin local wall-clock strings (IST +05:30) explicitly into UTC.
- Tracks server clock offset, round-trip uncertainty, and linear clock drift (ppm).
- Validates retrospective time windows (1h, 6h, 12h, 24h, 7d, 30d, custom) honestly
  against actual verified records without fabricating out-of-range history.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timedelta, timezone, tzinfo
import threading
import time
from typing import Any, Optional
from zoneinfo import ZoneInfo

import pandas as pd

DEFAULT_PROVIDER_TZ = ZoneInfo("Asia/Kolkata")  # UTC+05:30 observed on YaarWin API serviceTime
DEFAULT_DISPLAY_TZ = DEFAULT_PROVIDER_TZ
IST_DISPLAY_LABEL = "IST (UTC+05:30)"


def to_ist(val: Any) -> Optional[datetime]:
    """Convert any datetime, timestamp, or ISO string to timezone-aware IST (Asia/Kolkata).

    Naive values are treated as UTC (since storage and normalized columns are UTC).
    Returns None when conversion fails or input is null/NaT.
    """
    if val is None:
        return None
    try:
        ts = pd.Timestamp(val)
    except Exception:
        return None
    if pd.isna(ts):
        return None
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.tz_convert(DEFAULT_DISPLAY_TZ).to_pydatetime()


def now_ist(reference_utc: Optional[datetime] = None) -> datetime:
    """Return current (or referenced) wall-clock instant in Indian Standard Time (+05:30)."""
    base = reference_utc if reference_utc is not None else datetime.now(timezone.utc)
    converted = to_ist(base)
    return converted if converted is not None else datetime.now(DEFAULT_DISPLAY_TZ)


def format_ist_timestamp(
    val: Any,
    *,
    fmt: str = "%Y-%m-%d %H:%M:%S IST",
    fallback: str = "-",
) -> str:
    """Format a timestamp cleanly in Indian Standard Time (IST / +05:30)."""
    dt = to_ist(val)
    if dt is None:
        return fallback
    return dt.strftime(fmt)


def format_frame_timestamps_ist(
    df: pd.DataFrame,
    columns: tuple[str, ...] = ("timestamp_ist", "timestamp_utc", "event_time_utc", "created_at", "timestamp"),
    *,
    fmt: str = "%Y-%m-%d %H:%M:%S IST",
) -> pd.DataFrame:
    """Return a shallow copy of df with human-readable IST columns replacing/supplementing raw UTC."""
    if df is None or df.empty:
        return df
    out = df.copy()
    source_col = next(
        (c for c in ("timestamp_utc", "event_time_utc", "created_at", "timestamp") if c in out.columns),
        None,
    )
    if source_col is not None:
        parsed = pd.to_datetime(out[source_col], utc=True, errors="coerce", format="mixed")
        ist_series = parsed.dt.tz_convert(DEFAULT_DISPLAY_TZ)
        out["timestamp_ist"] = ist_series.dt.strftime(fmt).fillna("-")
    for col in columns:
        if col in out.columns and col != "timestamp_ist":
            parsed_col = pd.to_datetime(out[col], utc=True, errors="coerce", format="mixed")
            if parsed_col.notna().any():
                out[col] = parsed_col.dt.tz_convert(DEFAULT_DISPLAY_TZ).dt.strftime(fmt).fillna("-")
    return out


def filter_frame_by_ist_window(
    df: pd.DataFrame,
    window: str = "24h",
    *,
    custom_start: Optional[datetime] = None,
    custom_end: Optional[datetime] = None,
    reference_now: Optional[datetime] = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Filter a DataFrame using IST-aware custom boundaries and return IST-enriched metadata."""
    def _localize_ist(dt: Optional[Any]) -> Optional[datetime]:
        if dt is None:
            return None
        try:
            if pd.isna(dt):
                return None
        except (TypeError, ValueError):
            pass
        if isinstance(dt, str):
            ts_obj = pd.Timestamp(dt)
            dt_obj = ts_obj.to_pydatetime()
        elif isinstance(dt, datetime):
            dt_obj = dt
        else:
            dt_obj = pd.Timestamp(dt).to_pydatetime()
        if dt_obj.tzinfo is None:
            return dt_obj.replace(tzinfo=DEFAULT_DISPLAY_TZ)
        return dt_obj.astimezone(DEFAULT_DISPLAY_TZ)

    filtered, meta = filter_frame_by_time_window(
        df,
        window=window,
        custom_start=_localize_ist(custom_start),
        custom_end=_localize_ist(custom_end),
        reference_now=_localize_ist(reference_now),
    )
    enriched = dict(meta)
    enriched["timezone"] = IST_DISPLAY_LABEL
    for key in list(enriched.keys()):
        if key.endswith("_utc") and enriched[key] is not None:
            ist_key = key[:-4] + "_ist"
            enriched[ist_key] = format_ist_timestamp(enriched[key])
    return filtered, enriched

TIME_WINDOWS: dict[str, Optional[timedelta]] = {
    "1h": timedelta(hours=1),
    "6h": timedelta(hours=6),
    "12h": timedelta(hours=12),
    "24h": timedelta(hours=24),
    "7d": timedelta(days=7),
    "30d": timedelta(days=30),
    "all": None,
    "custom": None,
}


@dataclass(frozen=True)
class TimestampEnvelope:
    """Six-stage UTC provenance timestamps for every ingested draw."""

    provider_event_time_utc: str
    server_response_time_utc: Optional[str]
    receipt_time_utc: str
    ingestion_time_utc: str
    processing_time_utc: Optional[str] = None
    evaluation_time_utc: Optional[str] = None

    def to_dict(self) -> dict[str, Optional[str]]:
        return asdict(self)


@dataclass(frozen=True)
class ClockCalibrationSnapshot:
    """Current clock calibration metrics relative to an upstream time source."""

    source_id: str
    offset_ms: float
    uncertainty_ms: float
    drift_ppm: float
    rtt_ms: float
    samples_collected: int
    synchronized: bool
    last_calibrated_utc: str
    stale_threshold_ms: float = 5000.0

    @property
    def is_drifted(self) -> bool:
        return abs(self.offset_ms) > self.stale_threshold_ms

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["is_drifted"] = self.is_drifted
        return d


def _parse_tz(tz_spec: str | tzinfo | None) -> tzinfo:
    if tz_spec is None:
        return DEFAULT_PROVIDER_TZ
    if isinstance(tz_spec, tzinfo):
        return tz_spec
    text = str(tz_spec).strip()
    if text.upper() in {"UTC", "Z", "ETC/UTC"}:
        return timezone.utc
    if text.startswith(("+", "-")):
        sign = 1 if text[0] == "+" else -1
        rest = text[1:].strip()
        if ":" in rest:
            parts = rest.split(":", 1)
            hours = int(parts[0]) if parts[0] else 0
            mins = int(parts[1]) if len(parts) > 1 and parts[1] else 0
        elif rest.isdigit() and len(rest) == 4:
            hours = int(rest[:2])
            mins = int(rest[2:])
        elif rest.isdigit():
            hours = int(rest)
            mins = 0
        else:
            raise ValueError(f"Invalid timezone offset: {tz_spec}")
        return timezone(sign * timedelta(hours=hours, minutes=mins))
    return ZoneInfo(text)


def normalize_provider_timestamp_utc(
    raw_ts: Any,
    *,
    provider_tz: str | tzinfo = DEFAULT_PROVIDER_TZ,
) -> Optional[datetime]:
    """Convert raw provider timestamp string/epoch into timezone-aware UTC ``datetime``.

    Naive strings like ``"2026-11-12 07:37:58"`` from YaarWin carry no offset
    suffix and are localized explicitly to ``provider_tz`` (default IST ``+05:30``)
    before converting to UTC. Strings with explicit offsets/``Z`` preserve their offset.
    """
    if raw_ts is None:
        return None
    try:
        if pd.isna(raw_ts):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(raw_ts, datetime):
        if raw_ts.tzinfo is None:
            return raw_ts.replace(tzinfo=_parse_tz(provider_tz)).astimezone(timezone.utc)
        return raw_ts.astimezone(timezone.utc)
    import math
    import numbers

    if isinstance(raw_ts, numbers.Real) and not isinstance(raw_ts, bool):
        val = float(raw_ts)
        if not math.isfinite(val):
            return None
        if abs(val) > 1e12:
            val /= 1000.0
        return datetime.fromtimestamp(val, tz=timezone.utc)

    text = str(raw_ts).strip()
    if not text or text.lower() in {"nan", "none", "nat", "<na>"}:
        return None

    iso_candidate = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        parsed = datetime.fromisoformat(iso_candidate)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=_parse_tz(provider_tz))
        return parsed.astimezone(timezone.utc)
    except ValueError:
        pass

    ts = pd.to_datetime(text, errors="coerce")
    if pd.isna(ts):
        return None
    dt_obj = ts.to_pydatetime()
    if dt_obj.tzinfo is None:
        dt_obj = dt_obj.replace(tzinfo=_parse_tz(provider_tz))
    return dt_obj.astimezone(timezone.utc)


def build_timestamp_envelope(
    *,
    provider_event_time: Any,
    server_response_time: Any = None,
    receipt_time: Optional[datetime] = None,
    ingestion_time: Optional[datetime] = None,
    processing_time: Optional[datetime] = None,
    evaluation_time: Optional[datetime] = None,
    provider_tz: str | tzinfo = DEFAULT_PROVIDER_TZ,
) -> TimestampEnvelope:
    """Create a complete six-timestamp UTC provenance envelope."""
    now = datetime.now(timezone.utc)
    rec = (receipt_time or now).astimezone(timezone.utc)
    ing = (ingestion_time or rec).astimezone(timezone.utc)
    prov = normalize_provider_timestamp_utc(provider_event_time, provider_tz=provider_tz) or rec
    srv = normalize_provider_timestamp_utc(server_response_time, provider_tz=provider_tz)
    proc = processing_time.astimezone(timezone.utc).isoformat() if processing_time else None
    evl = evaluation_time.astimezone(timezone.utc).isoformat() if evaluation_time else None
    return TimestampEnvelope(
        provider_event_time_utc=prov.isoformat(),
        server_response_time_utc=srv.isoformat() if srv is not None else None,
        receipt_time_utc=rec.isoformat(),
        ingestion_time_utc=ing.isoformat(),
        processing_time_utc=proc,
        evaluation_time_utc=evl,
    )


class TimeService:
    """Thread-safe UTC calibration tracker with RTT uncertainty and drift estimation."""

    def __init__(self, max_samples: int = 128) -> None:
        self._lock = threading.RLock()
        self._max_samples = max(8, int(max_samples))
        self._samples: list[tuple[float, float, float, str]] = []  # (mono_s, offset_ms, rtt_ms, source_id)
        self._latest_offset_ms: float = 0.0
        self._latest_rtt_ms: float = 0.0
        self._latest_uncertainty_ms: float = 0.0
        self._drift_ppm: float = 0.0
        self._source_id: str = "local_utc"
        self._last_calibrated_utc: str = datetime.now(timezone.utc).isoformat()
        self._synchronized: bool = False

    def utc_now(self) -> datetime:
        """Return corrected UTC estimate using bounded calibrated offset."""
        with self._lock:
            offset_ms = self._latest_offset_ms if self._synchronized else 0.0
        # Guard against applying corrupted extreme offsets silently
        bounded_ms = max(-30_000.0, min(30_000.0, offset_ms))
        return datetime.now(timezone.utc) + timedelta(milliseconds=bounded_ms)

    def record_server_sample(
        self,
        *,
        source_id: str,
        server_time: Any,
        request_sent_utc: datetime,
        response_received_utc: datetime,
        provider_tz: str | tzinfo = DEFAULT_PROVIDER_TZ,
    ) -> ClockCalibrationSnapshot:
        """Record a request/response midpoint sample to estimate offset, uncertainty, and drift."""
        srv_utc = normalize_provider_timestamp_utc(server_time, provider_tz=provider_tz)
        rtt_ms = max(0.0, (response_received_utc - request_sent_utc).total_seconds() * 1000.0)
        if srv_utc is None:
            return self.get_snapshot()

        midpoint_utc = request_sent_utc + timedelta(milliseconds=rtt_ms / 2.0)
        offset_ms = (srv_utc - midpoint_utc).total_seconds() * 1000.0
        uncertainty_ms = round(rtt_ms / 2.0 + 1000.0, 2)  # +1s server quantization slack

        with self._lock:
            mono_now = time.monotonic()
            self._samples.append((mono_now, offset_ms, rtt_ms, source_id))
            if len(self._samples) > self._max_samples:
                self._samples = self._samples[-self._max_samples :]

            # Robust median over recent lowest-RTT samples
            recent = self._samples[-min(len(self._samples), 16) :]
            lowest_rtt = sorted(recent, key=lambda s: s[2])[: max(1, len(recent) // 2 or len(recent))]
            offsets = sorted(s[1] for s in lowest_rtt)
            mid = len(offsets) // 2
            self._latest_offset_ms = offsets[mid]
            self._latest_rtt_ms = rtt_ms
            self._latest_uncertainty_ms = uncertainty_ms
            self._source_id = source_id
            self._synchronized = True
            self._last_calibrated_utc = datetime.now(timezone.utc).isoformat()

            if len(self._samples) >= 3:
                dt_span = self._samples[-1][0] - self._samples[0][0]
                if dt_span >= 5.0:
                    d_offset_s = (self._samples[-1][1] - self._samples[0][1]) / 1000.0
                    self._drift_ppm = round((d_offset_s / dt_span) * 1_000_000.0, 3)

            return self.get_snapshot()

    def get_snapshot(self) -> ClockCalibrationSnapshot:
        with self._lock:
            return ClockCalibrationSnapshot(
                source_id=self._source_id,
                offset_ms=round(self._latest_offset_ms, 2),
                uncertainty_ms=round(self._latest_uncertainty_ms, 2),
                drift_ppm=round(self._drift_ppm, 3),
                rtt_ms=round(self._latest_rtt_ms, 2),
                samples_collected=len(self._samples),
                synchronized=self._synchronized,
                last_calibrated_utc=self._last_calibrated_utc,
            )


_GLOBAL_TIME_SERVICE: Optional[TimeService] = None
_TIME_SERVICE_LOCK = threading.Lock()


def get_time_service() -> TimeService:
    global _GLOBAL_TIME_SERVICE
    with _TIME_SERVICE_LOCK:
        if _GLOBAL_TIME_SERVICE is None:
            _GLOBAL_TIME_SERVICE = TimeService()
        return _GLOBAL_TIME_SERVICE


def filter_frame_by_time_window(
    df: pd.DataFrame,
    window: str = "24h",
    *,
    custom_start: Optional[datetime] = None,
    custom_end: Optional[datetime] = None,
    reference_now: Optional[datetime] = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Slice ``df`` by a verified UTC window (``1h``, ``6h``, ``12h``, ``24h``, ``7d``, ``30d``, ``all``, ``custom``).

    Never synthesizes or stretches data when a window has insufficient timestamped coverage;
    reports explicit ``verified_available`` and ``reason`` metadata instead.
    """
    if df is None or df.empty:
        return (pd.DataFrame() if df is None else df.iloc[0:0].copy()), {
            "window": window,
            "verified_available": False,
            "rows_matched": 0,
            "rows_total": 0,
            "reason": "No records loaded.",
        }

    ts_col = (
        "timestamp"
        if "timestamp" in df.columns
        else ("event_time_utc" if "event_time_utc" in df.columns else None)
    )
    if window == "all" or ts_col is None:
        return df.copy(), {
            "window": window if ts_col is not None else "all",
            "verified_available": len(df) > 0,
            "rows_matched": len(df),
            "rows_total": len(df),
            "reason": None if ts_col is not None else "Dataset has no timestamp column; showing full historical series.",
        }

    ts = pd.to_datetime(df[ts_col], utc=True, errors="coerce", format="mixed")
    valid_ts = ts.notna()
    if not valid_ts.any():
        if window in {"1h", "6h", "12h", "24h", "7d", "30d", "custom"}:
            return df.iloc[0:0].copy(), {
                "window": window,
                "verified_available": False,
                "rows_matched": 0,
                "rows_total": len(df),
                "reason": "Records lack verified UTC timestamps for time-window filtering.",
            }
        return df.copy(), {
            "window": window,
            "verified_available": True,
            "rows_matched": len(df),
            "rows_total": len(df),
            "reason": None,
        }

    def _to_utc_ts(val: Any) -> pd.Timestamp:
        t = pd.Timestamp(val)
        return t.tz_convert("UTC") if t.tzinfo is not None else t.tz_localize("UTC")

    end_ts = _to_utc_ts(custom_end if custom_end is not None else (reference_now if reference_now is not None else ts.max()))
    if window == "custom":
        start_ts = _to_utc_ts(custom_start if custom_start is not None else ts.min())
    else:
        delta = TIME_WINDOWS.get(window)
        if delta is None:
            return df.copy(), {
                "window": window,
                "verified_available": True,
                "rows_matched": len(df),
                "rows_total": len(df),
                "reason": None,
            }
        start_ts = end_ts - pd.Timedelta(delta)

    mask = valid_ts & (ts >= start_ts) & (ts <= end_ts)
    sliced = df.loc[mask].copy()
    return sliced, {
        "window": window,
        "verified_available": not sliced.empty,
        "rows_matched": int(len(sliced)),
        "rows_total": int(len(df)),
        "start_utc": start_ts.isoformat(),
        "end_utc": end_ts.isoformat(),
        "earliest_data_utc": ts.min().isoformat(),
        "latest_data_utc": ts.max().isoformat(),
        "reason": None if not sliced.empty else f"No verified records exist within [{start_ts.isoformat()}, {end_ts.isoformat()}].",
    }
