"""Live data ingestion service, clock synchronization, multi-source failover, and persistent queueing.

Restores and hardens V1 ``WinGoDataFetcher`` capabilities:
- Continuous HTTP polling against YaarWin REST endpoints (or custom HTTP/simulation sources).
- Strict TLS verification (``ssl.create_default_context()`` — ``verify=False`` / ``CERT_NONE`` prohibited).
- Authoritative UTC normalization via ``time_service.clock`` (converting YaarWin IST +05:30 to UTC).
- Exact 17-digit YaarWin midnight rollover handling (``20261111100052880`` -> ``20261112100050001``).
- Single-flight request coalescing & SWR caching for clock sync and live sync.
- Multi-source health tracking, circuit breakers, automatic failover/failback.
- Optional WebSocket streaming client with automatic polling fallback.
- Persistent bounded FIFO queue so transient DB locks or crashes never drop ingested rounds.
"""

from __future__ import annotations

import atexit
from collections import deque
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
from pathlib import Path
import random
import ssl
import threading
import time
from typing import Any, Callable, Optional
import urllib.error
import urllib.request
import uuid

import pandas as pd

from core.config import BIG_SMALL_BY_NUMBER, COLOURS_BY_NUMBER
from core.ingest import normalize_records
from core.temporal import advance_yaarwin_period
from core.validation import validate_records
from database.connection import (
    get_db_path,
    get_db_watermark,
    invalidate_db_watermark,
    is_duckdb_lock_error,
    scoped_connection,
)
from database.repository import (
    get_period_gaps,
    load_all_records,
    load_records_decoupled,
    save_import_batch,
    save_raw_rows,
    save_records,
    save_round_telemetry,
    stage_live_parquet_snapshot,
    commit_staged_parquet,
)
from database.schema import initialize_schema
from ingestion.queue import PersistentBoundedQueue
from ingestion.sources import MultiSourceIngestionManager, build_default_source_registry
from ingestion.ws_client import WinGoWebSocketClient
from services.system_monitor import inc_counter, new_correlation_id, record_error_event, record_latency
from time_service.clock import (
    IST_DISPLAY_LABEL,
    build_timestamp_envelope,
    format_ist_timestamp,
    get_time_service,
    normalize_provider_timestamp_utc,
)

logger = logging.getLogger(__name__)

_YAARWIN_BASE_URL = "https://api.yaarwapi62in.com/api/webapi"
_YAARWIN_HEADERS = {
    "Content-Type": "application/json; charset=UTF-8",
    "Accept": "application/json, text/plain, */*",
    "Origin": "https://yaarwin1.com",
    "Referer": "https://yaarwin1.com/",
    "tenant": "ar095",
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
}
_CHANNEL_BY_TYPE_ID = {30: "wingo_30s", 1: "wingo_1m", 2: "wingo_3m", 3: "wingo_5m"}


_YAARWIN_SIG_EXCLUDED = frozenset({"signature", "timestamp", "track", "xosoBettingData"})


def _sign_yaarwin_payload(body: dict[str, Any]) -> str:
    """Compute the YaarWin sorted-JSON uppercase MD5 request signature.

    Excludes ``timestamp``, ``signature``, ``track``, ``xosoBettingData``, and
    ``None`` / empty-string values to match YaarWin's server verification rule.
    """
    sorted_body = {
        k: body[k]
        for k in sorted(body.keys())
        if k not in _YAARWIN_SIG_EXCLUDED and body[k] is not None and body[k] != ""
    }
    raw = json.dumps(sorted_body, separators=(",", ":"), ensure_ascii=False)
    return hashlib.md5(raw.encode("utf-8")).hexdigest().upper()


class WinGoDataFetcher:
    """Thread-safe continuous ingestion service with clock sync, failover, and persistent queueing."""

    def __init__(
        self,
        interval: float = 30.0,
        mode: str = "yaarwin",
        source_url: Optional[str] = None,
        yaarwin_type_id: int = 30,
        db_path: Optional[str | Path] = None,
        sync_clock: bool = True,
        queue_path: Optional[str | Path] = None,
        ws_url: Optional[str] = None,
        max_queue_items: int = 10_000,
        max_queue_age_seconds: float = 86_400.0,
    ) -> None:
        self.interval = max(0.05, float(interval))
        self.mode = (mode or "yaarwin").lower().strip()
        self.source_url = source_url
        self.yaarwin_type_id = int(yaarwin_type_id)
        self.db_path = Path(db_path).resolve() if db_path is not None else get_db_path()
        self.sync_clock = bool(sync_clock)

        self._session_id = uuid.uuid4().hex[:8]
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._is_running = False
        self._is_paused = False

        self._buffer: deque[dict[str, Any]] = deque(maxlen=500)
        self._persisted_periods: set[str] = set()
        self._listeners: list[Callable[[dict[str, Any]], None]] = []

        self._last_fetch_time: Optional[datetime] = None
        self._next_fetch_time: Optional[datetime] = None
        self._last_period: Optional[str] = None
        self._last_error: Optional[str] = None
        self._rounds_fetched_count: int = 0
        self._consecutive_failures: int = 0
        self._sim_counter: int = 0
        self._last_heal_mono: Optional[float] = None

        # Single-flight & SWR caches
        self._clock_inflight: Optional[threading.Event] = None
        self._clock_cache: Optional[dict[str, Any]] = None
        self._clock_cache_mono: float = 0.0

        self._sync_inflight: Optional[threading.Event] = None
        self._sync_cache: Optional[dict[str, Any]] = None
        self._sync_cache_mono: float = 0.0

        # Circuit breaker for YaarWin HTTP errors
        self._circuit_open_until_mono: float = 0.0

        # Modular time, queue, multi-source, and WS subsystems
        self.time_service = get_time_service()
        if queue_path is None:
            q_dir = self.db_path.parent
            queue_path = q_dir / f".{self.db_path.stem}_ingestion_queue.sqlite"
        self.queue = PersistentBoundedQueue(
            queue_path,
            max_items=max_queue_items,
            max_age_seconds=max_queue_age_seconds,
        )
        self.source_manager = MultiSourceIngestionManager(
            build_default_source_registry(
                yaarwin_type_id=self.yaarwin_type_id,
                custom_http_url=self.source_url,
                ws_url=ws_url,
                include_simulation_fallback=(self.mode == "simulation"),
            )
        )
        self.ws_client = WinGoWebSocketClient(
            ws_url=ws_url,
            on_message=self._handle_ws_payload,
        )

        # Ensure DB schema ready
        try:
            with scoped_connection(self.db_path, read_only=False, timeout=5.0) as conn:
                initialize_schema(conn)
        except Exception as exc:
            logger.debug("Deferred schema init for '%s': %s", self.db_path, exc)

        # Warm in-memory ringbuffer immediately from DB so UI has zero-latency cache on startup
        try:
            if self.db_path.exists():
                self.warm_buffer_from_db(limit=120)
        except Exception as wb_exc:
            logger.debug("Startup warm buffer notice: %s", wb_exc)

    # -----------------------------------------------------------------------
    # Lifecycle Controls (Start / Stop / Pause / Resume / Reconnect)
    # -----------------------------------------------------------------------

    def start(self) -> bool:
        """Start the background poller thread and optional WebSocket listener."""
        with self._lock:
            if self._is_running:
                return False
            self._stop_event.clear()
            self._pause_event.clear()
            self._is_paused = False
            self._is_running = True
            self._thread = threading.Thread(
                target=self._worker_loop,
                name=f"WinGoFetcherThread-{self._session_id}",
                daemon=True,
            )
            self._thread.start()
        if self.ws_client.ws_url:
            self.ws_client.start()
        logger.info("WinGoDataFetcher started (mode=%s, interval=%.2fs)", self.mode, self.interval)
        return True

    def stop(self) -> bool:
        """Signal the background poller thread and WebSocket client to stop."""
        with self._lock:
            if not self._is_running:
                return False
            self._is_running = False
            self._is_paused = False
            self._stop_event.set()
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=4.0)
        self.ws_client.stop()
        with self._lock:
            self._thread = None
            self._next_fetch_time = None
        logger.info("WinGoDataFetcher stopped.")
        return True

    def pause(self) -> bool:
        with self._lock:
            if not self._is_running or self._is_paused:
                return False
            self._is_paused = True
            self._pause_event.set()
            return True

    def resume(self) -> bool:
        with self._lock:
            if not self._is_running or not self._is_paused:
                return False
            self._is_paused = False
            self._pause_event.clear()
            return True

    def reconnect(self) -> dict[str, Any]:
        """Reset circuit breakers and execute an immediate synchronization tick."""
        with self._lock:
            self._circuit_open_until_mono = 0.0
            self._consecutive_failures = 0
            self._clock_cache = None
            self._sync_cache = None
        if self.ws_client.ws_url:
            self.ws_client.stop()
            self.ws_client.start()
        return self.tick_once()

    def is_running(self) -> bool:
        with self._lock:
            return self._is_running and self._thread is not None and self._thread.is_alive()

    def is_paused(self) -> bool:
        with self._lock:
            return self._is_paused

    # -----------------------------------------------------------------------
    # Worker Loop & Delay Scheduling
    # -----------------------------------------------------------------------

    def _upsert_buffer_rows(self, rows: list[dict[str, Any]]) -> None:
        """Insert or update buffered rounds keyed strictly by unique period string."""
        if not rows:
            return
        with self._lock:
            by_period: dict[str, dict[str, Any]] = {}
            order: list[str] = []
            for existing in self._buffer:
                p = str(existing.get("period") or "").strip()
                if not p:
                    continue
                if p not in by_period:
                    order.append(p)
                by_period[p] = existing
            for row in rows:
                p = str(row.get("period") or "").strip()
                if not p:
                    continue
                merged = dict(by_period.get(p, {}))
                for col, val in row.items():
                    if val is not None and str(val) != "NaT":
                        merged[col] = val
                if p not in by_period:
                    order.append(p)
                by_period[p] = merged
            from core.temporal import sort_key_for_period
            order_sorted = sorted(by_period.keys(), key=sort_key_for_period)
            self._buffer.clear()
            maxlen = self._buffer.maxlen or 300
            for p in order_sorted[-maxlen:]:
                self._buffer.append(by_period[p])
        try:
            from database.repository import DrawRingBuffer
            DrawRingBuffer.get_instance().push_many(rows)
        except Exception as rb_exc:
            logger.debug("DrawRingBuffer push notice: %s", rb_exc)

    def _compute_next_delay(self) -> float:
        if self.mode == "yaarwin" and self.sync_clock:
            with self._lock:
                cached = dict(self._clock_cache) if self._clock_cache else None
            now_ts = self.time_service.utc_now().timestamp()
            if not cached or cached.get("end_epoch") is None or float(cached["end_epoch"]) <= now_ts + 0.05:
                try:
                    cached = self.get_live_clock_sync(timeout=2.5, force=True)
                except Exception:
                    pass
            if cached and cached.get("end_epoch") is not None:
                rem = float(cached["end_epoch"]) - self.time_service.utc_now().timestamp()
                if 0.0 < rem <= max(self.interval * 2.0, 60.0):
                    return max(0.5, rem + 1.5)
                if -2.0 <= rem <= 0.0:
                    return 1.2
        return self.interval

    def _worker_loop(self) -> None:
        self.tick_once()
        while not self._stop_event.is_set():
            if self._pause_event.is_set():
                if self._stop_event.wait(timeout=0.25):
                    break
                continue
            delay = self._compute_next_delay()
            now = datetime.now(timezone.utc)
            with self._lock:
                self._next_fetch_time = datetime.fromtimestamp(now.timestamp() + delay, tz=timezone.utc)
            if self._stop_event.wait(timeout=delay):
                break
            if self._pause_event.is_set():
                continue

            # Execute transition tick
            res = self.tick_once()
            # If YaarWin mode and no new records were added at the boundary (e.g. server delay),
            # execute rapid micro-burst retries (up to 4 attempts at 1.1s intervals)
            # until the newly settled draw is fetched with zero lag.
            if self.mode == "yaarwin" and not res.get("records_added"):
                for _attempt in range(4):
                    if self._stop_event.wait(timeout=1.1):
                        break
                    if self._pause_event.is_set():
                        break
                    res = self.tick_once()
                    if int(res.get("records_added", 0)) > 0:
                        break

    # -----------------------------------------------------------------------
    # Core Ingestion Execution & Queue Drain
    # -----------------------------------------------------------------------

    def _handle_ws_payload(self, payload: dict[str, Any]) -> None:
        """Enqueue verified incoming WebSocket JSON frames into the persistent queue."""
        ch = _CHANNEL_BY_TYPE_ID.get(self.yaarwin_type_id, f"wingo_t{self.yaarwin_type_id}")
        self.queue.enqueue(payload, source_id="websocket_stream", channel_id=ch)

    def drain_persistent_queue(self, max_items: int = 100) -> dict[str, Any]:
        """Replay queued envelopes into DuckDB whenever lock/storage recovers."""
        claimed = self.queue.dequeue_batch(limit=max_items, lease_seconds=30.0)
        if not claimed:
            return {"claimed": 0, "persisted": 0, "requeued": 0, "dead_lettered": 0}

        persisted_total = 0
        requeued = 0
        dead_lettered = 0
        for env in claimed:
            rows = self._extract_records_from_json(env.payload)
            if not rows:
                self.queue.nack(env.queue_id, error="Unparseable payload", max_retries=3)
                continue
            raw_df = pd.DataFrame(rows)
            try:
                norm, _ = normalize_records(raw_df, default_channel_id=env.channel_id)
                clean, _, _ = validate_records(norm)
                if clean.empty:
                    self.queue.ack(env.queue_id)
                    continue
                saved = self._persist_to_database(
                    raw_df=raw_df,
                    clean_df=clean,
                    source_type=env.source_id,
                )
                persisted_total += saved
                self.queue.ack(env.queue_id)
            except Exception as exc:
                status = self.queue.nack(env.queue_id, error=str(exc), max_retries=5)
                if status == "dead_lettered":
                    dead_lettered += 1
                else:
                    requeued += 1
        return {
            "claimed": len(claimed),
            "persisted": persisted_total,
            "requeued": requeued,
            "dead_lettered": dead_lettered,
        }

    def tick_once(self) -> dict[str, Any]:
        """Execute one synchronous ingestion tick with failover, queueing, and telemetry."""
        cid = new_correlation_id()
        t_start = time.perf_counter()
        now = datetime.now(timezone.utc)
        result: dict[str, Any] = {
            "timestamp": now.isoformat(),
            "correlation_id": cid,
            "mode": self.mode,
            "success": False,
            "records_added": 0,
            "queued": False,
            "source_used": None,
            "round": None,
            "error": None,
        }

        try:
            # First flush any backed-up persistent queue batches opportunistically
            self.drain_persistent_queue(max_items=25)

            persisted_source_type: str = self.mode
            raw_df: Optional[pd.DataFrame] = None
            source_used = self.mode

            if self.mode == "yaarwin":
                for cand in self.source_manager.get_candidate_chain(allow_fallback=False):
                    req_t0 = time.perf_counter()
                    try:
                        if cand.source_type == "yaarwin":
                            # Avoid pageSize=10: YaarWin caches pageSize=10 ~20s longer than pageSize=20
                            raw_df = self._fetch_yaarwin_data(page_size=20, page_no=1, type_id=cand.type_id)
                            source_used = cand.source_id
                            persisted_source_type = "yaarwin_live"
                        elif cand.source_type == "http" and cand.endpoint_url:
                            raw_df = self._fetch_http_data(cand.endpoint_url)
                            source_used = cand.source_id
                            persisted_source_type = "http_live"
                        else:
                            raise RuntimeError(
                                f"Source '{cand.source_id}' ({cand.source_type}) disabled: live-only ingestion forbids simulation fallback."
                            )

                        if raw_df is not None and not raw_df.empty:
                            lat_ms = (time.perf_counter() - req_t0) * 1000.0
                            self.source_manager.record_success(
                                cand.source_id, latency_ms=lat_ms, records_count=len(raw_df)
                            )
                            break
                    except Exception as src_exc:
                        self.source_manager.record_failure(cand.source_id, error=str(src_exc))
                        logger.warning("Source '%s' failed (%s); failing over", cand.source_id, src_exc)
                        raw_df = None
            elif self.mode == "http":
                raw_df = self._fetch_http_data()
                persisted_source_type = "http_live"
                source_used = "custom_http"
            else:
                raw_df = self._generate_simulated_round()
                persisted_source_type = "simulation"
                source_used = "simulation"

            if raw_df is None or raw_df.empty:
                raise ValueError("No data returned from any configured fetch source.")

            t_norm0 = time.perf_counter()
            default_ch = (
                "simulation_fallback"
                if persisted_source_type in {"simulation_fallback", "simulation"}
                else _CHANNEL_BY_TYPE_ID.get(self.yaarwin_type_id, f"wingo_t{self.yaarwin_type_id}")
            )
            normalized, _ = normalize_records(raw_df, default_channel_id=default_ch)
            clean, _, _ = validate_records(normalized)
            record_latency("normalization", (time.perf_counter() - t_norm0) * 1000.0)
            if clean.empty:
                raise ValueError("Fetched records rejected during validation.")

            db_locked = False
            t_persist0 = time.perf_counter()
            try:
                records_saved = self._persist_to_database(
                    raw_df=raw_df,
                    clean_df=clean,
                    source_type=persisted_source_type,
                )
                record_latency("persistence", (time.perf_counter() - t_persist0) * 1000.0)
            except Exception as db_exc:
                if is_duckdb_lock_error(db_exc):
                    logger.warning("DuckDB lock busy; persisting batch to bounded queue (%s)", db_exc)
                    payload_rows = raw_df.to_dict(orient="records")
                    self.queue.enqueue(
                        {"data": {"list": payload_rows}},
                        source_id=persisted_source_type,
                        channel_id=default_ch,
                        correlation_id=cid,
                    )
                    records_saved = 0
                    db_locked = True
                    result["queued"] = True
                else:
                    raise

            batch_rows = clean.tail(20).to_dict(orient="records")
            fetch_hhmmss = now.strftime("%H:%M:%S")
            for row in batch_rows:
                row.setdefault("fetch_time", fetch_hhmmss)
                row.setdefault("source_used", source_used)
            latest_row = dict(batch_rows[-1])
            latest_row["fetch_time"] = fetch_hhmmss
            latest_row["source_used"] = source_used

            self._upsert_buffer_rows(batch_rows)
            with self._lock:
                self._last_fetch_time = now
                self._last_period = str(latest_row.get("period", ""))
                self._rounds_fetched_count += records_saved
                self._last_error = None
                self._consecutive_failures = 0

            inc_counter("ingestion_success_total")
            record_latency("ingestion", (time.perf_counter() - t_start) * 1000.0)
            result["success"] = True
            result["records_added"] = records_saved
            result["db_locked"] = db_locked
            result["source_used"] = source_used
            result["round"] = latest_row

            if records_saved > 0:
                for listener in list(self._listeners):
                    try:
                        listener(latest_row)
                    except Exception as cb_err:
                        logger.warning("Listener error: %s", cb_err)
        except Exception as exc:
            err_msg = str(exc)
            with self._lock:
                self._last_error = err_msg
                self._consecutive_failures += 1
            record_error_event("ingestion", err_msg, correlation_id=cid)
            result["error"] = err_msg
        return result

    # -----------------------------------------------------------------------
    # Simulation & Period Advancement (Rollover-Safe)
    # -----------------------------------------------------------------------

    def _compute_next_period(self, now: datetime) -> str:
        with self._lock:
            self._sim_counter += 1
            base_epoch = int(now.timestamp()) // max(1, int(round(self.interval)))
            seq = ((base_epoch + self._sim_counter) % 2880) + 1
            return f"SIM-{now.strftime('%Y%m%d')}{seq:04d}"

    def _generate_simulated_round(self) -> pd.DataFrame:
        now = self.time_service.utc_now()
        period = self._compute_next_period(now)
        num = random.randint(0, 9)
        bs = BIG_SMALL_BY_NUMBER[num]
        colors = "|".join(COLOURS_BY_NUMBER[num])
        return pd.DataFrame(
            [
                {
                    "channel_id": "simulation_fallback",
                    "period": period,
                    "timestamp": now.isoformat(),
                    "number": num,
                    "big_small": bs,
                    "colors": colors,
                }
            ]
        )

    @staticmethod
    def _advance_issue_str(issue: str, steps: int = 1) -> str:
        """Advance period identifier respecting YaarWin midnight rollover (F-26)."""
        text = str(issue or "").strip()
        yw_next = advance_yaarwin_period(text, steps=steps)
        if yw_next is not None:
            return yw_next
        if text.isdigit():
            val = max(1, int(text) + int(steps))
            return str(val).zfill(len(text))
        return text

    # -----------------------------------------------------------------------
    # YaarWin / HTTP Strict-TLS Endpoints + Single-Flight SWR Clocks
    # -----------------------------------------------------------------------

    def _post_yaarwin_api(
        self,
        endpoint: str,
        payload: dict[str, Any],
        timeout: float = 10.0,
    ) -> dict[str, Any]:
        """POST JSON request with strict TLS certificate validation (`verify=True`)."""
        req_body = dict(payload)
        req_body.setdefault("random", uuid.uuid4().hex)
        req_body["signature"] = _sign_yaarwin_payload(req_body)
        req_body.setdefault("timestamp", int(time.time()))
        data = json.dumps(req_body, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{_YAARWIN_BASE_URL}/{endpoint}",
            data=data,
            headers=_YAARWIN_HEADERS,
            method="POST",
        )
        # Strict TLS enforcement: default system/certifi CA verification (never CERT_NONE)
        ctx = ssl.create_default_context()
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                raw_bytes = resp.read()
        except TypeError:
            # Handle unit tests that mock urlopen(req, timeout=...) without 'context' kwarg
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_bytes = resp.read()
        parsed = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError(f"Unexpected YaarWin API response type: {type(parsed).__name__}")
        return parsed

    def _mark_periods_persisted(self, periods: list[str]) -> None:
        with self._lock:
            self._persisted_periods.update(str(p) for p in periods if p)
            if len(self._persisted_periods) > 20_000:
                self._persisted_periods = set(list(self._persisted_periods)[-10_000:])

    def _compute_cached_clock_view(self, cached: dict[str, Any], now_mono: float) -> tuple[dict[str, Any], bool]:
        """Advance cached countdown view smoothly without spamming upstream APIs."""
        view = dict(cached)
        interval_s = max(1.0, float(view.get("interval_seconds", self.interval or 30.0)))
        end_epoch = view.get("end_epoch")
        now_utc = self.time_service.utc_now()
        if end_epoch is not None:
            rem = float(end_epoch) - now_utc.timestamp()
            if rem <= 0.0:
                steps_ahead = int((-rem) // interval_s) + 1
                new_end_epoch = float(end_epoch) + steps_ahead * interval_s
                new_rem = max(0.0, new_end_epoch - now_utc.timestamp())
                view["issue_number"] = self._advance_issue_str(str(view.get("issue_number", "")), steps_ahead)
                view["end_epoch"] = new_end_epoch
                view["end_epoch_ms"] = int(round(new_end_epoch * 1000))
                view["remaining_seconds"] = round(new_rem, 2)
                view["server_time"] = now_utc.isoformat()
                view["server_time_ist"] = format_ist_timestamp(now_utc)
                view["end_time_ist"] = format_ist_timestamp(datetime.fromtimestamp(new_end_epoch, tz=timezone.utc))
                view["timezone"] = IST_DISPLAY_LABEL
                return view, True
            view["remaining_seconds"] = round(rem, 2)
            view["end_epoch_ms"] = int(round(float(end_epoch) * 1000))
            view["server_time_ist"] = format_ist_timestamp(now_utc)
            view["end_time_ist"] = format_ist_timestamp(datetime.fromtimestamp(float(end_epoch), tz=timezone.utc))
            view["timezone"] = IST_DISPLAY_LABEL
        return view, False

    def get_live_clock_sync(self, timeout: float = 2.5, force: bool = False) -> dict[str, Any]:
        """Return synchronized round countdown metadata using single-flight coalescing & UTC normalization."""
        now_mono = time.monotonic()
        with self._lock:
            if not force and self._clock_cache is not None and (now_mono - self._clock_cache_mono) < 3.0:
                view, _ = self._compute_cached_clock_view(self._clock_cache, now_mono)
                view["cache_hit"] = True
                return view

            if self._circuit_open_until_mono > now_mono:
                return self._fallback_clock_snapshot(reason="circuit_open")

            if self._clock_inflight is not None:
                ev = self._clock_inflight
                is_leader = False
            else:
                ev = threading.Event()
                self._clock_inflight = ev
                is_leader = True

        if not is_leader:
            ev.wait(timeout=max(0.5, timeout))
            with self._lock:
                if self._clock_cache is not None:
                    view, _ = self._compute_cached_clock_view(self._clock_cache, time.monotonic())
                    view["coalesced"] = True
                    return view
                return self._fallback_clock_snapshot(reason="coalesced_fallback")

        try:
            t_req = datetime.now(timezone.utc)
            payload = {
                "language": 0,
                "random": uuid.uuid4().hex,
                "timestamp": int(t_req.timestamp()),
                "typeId": self.yaarwin_type_id,
            }
            resp = self._post_yaarwin_api("GetGameIssue", payload, timeout=timeout)
            t_resp = datetime.now(timezone.utc)
            data = resp.get("data") or {}
            if resp.get("code") != 0 or not isinstance(data, dict) or not data.get("issueNumber"):
                raise ValueError(f"GetGameIssue failed: {resp.get('msg') or resp}")

            interval_m = float(data.get("intervalM") or (self.interval / 60.0))
            interval_s = max(5.0, interval_m * 60.0)
            srv_utc = normalize_provider_timestamp_utc(data.get("serviceTime")) or t_resp
            end_utc = normalize_provider_timestamp_utc(data.get("endTime")) or (
                t_resp + timedelta(seconds=interval_s)
            )
            start_utc = normalize_provider_timestamp_utc(data.get("startTime")) or (
                end_utc - timedelta(seconds=interval_s)
            )
            cal = self.time_service.record_server_sample(
                source_id="yaarwin_clock",
                server_time=srv_utc,
                request_sent_utc=t_req,
                response_received_utc=t_resp,
            )
            remaining = max(0.0, (end_utc - srv_utc).total_seconds())
            snap = {
                "synced": True,
                "source": "yaarwin_api",
                "type_id": self.yaarwin_type_id,
                "channel_id": _CHANNEL_BY_TYPE_ID.get(self.yaarwin_type_id, f"wingo_t{self.yaarwin_type_id}"),
                "issue_number": str(data["issueNumber"]),
                "start_time": start_utc.isoformat(),
                "end_time": end_utc.isoformat(),
                "start_time_ist": format_ist_timestamp(start_utc),
                "end_time_ist": format_ist_timestamp(end_utc),
                "end_epoch": end_utc.timestamp(),
                "end_epoch_ms": int(round(end_utc.timestamp() * 1000)),
                "server_time": srv_utc.isoformat(),
                "server_time_ist": format_ist_timestamp(srv_utc),
                "timezone": IST_DISPLAY_LABEL,
                "remaining_seconds": round(remaining, 2),
                "interval_seconds": interval_s,
                "offset_ms": cal.offset_ms,
                "uncertainty_ms": cal.uncertainty_ms,
                "drift_ppm": cal.drift_ppm,
                "circuit_open": False,
            }
            with self._lock:
                self._clock_cache = dict(snap)
                self._clock_cache_mono = time.monotonic()
            return snap
        except Exception as exc:
            logger.debug("Live clock sync failed (%s); returning calibrated UTC fallback", exc)
            return self._fallback_clock_snapshot(reason=str(exc))
        finally:
            with self._lock:
                self._clock_inflight = None
            ev.set()

    def _fallback_clock_snapshot(self, *, reason: str) -> dict[str, Any]:
        now_utc = self.time_service.utc_now()
        step_s = 30.0 if self.yaarwin_type_id == 30 else max(30.0, self.interval)
        epoch = now_utc.timestamp()
        next_boundary = ((int(epoch) // int(step_s)) + 1) * float(step_s)
        rem = max(0.5, next_boundary - epoch)
        end_dt = datetime.fromtimestamp(next_boundary, tz=timezone.utc)
        with self._lock:
            last_p = self._last_period or ""
            circuit_open = self._circuit_open_until_mono > time.monotonic()
        issue_num = (advance_yaarwin_period(last_p, steps=1) or last_p) if last_p else ""
        return {
            "synced": False,
            "source": "ist_clock_fallback",
            "reason": reason[:200],
            "type_id": self.yaarwin_type_id,
            "channel_id": _CHANNEL_BY_TYPE_ID.get(self.yaarwin_type_id, f"wingo_t{self.yaarwin_type_id}"),
            "issue_number": issue_num,
            "end_epoch": next_boundary,
            "end_epoch_ms": int(round(next_boundary * 1000)),
            "server_time": now_utc.isoformat(),
            "server_time_ist": format_ist_timestamp(now_utc),
            "end_time": end_dt.isoformat(),
            "end_time_ist": format_ist_timestamp(end_dt),
            "timezone": IST_DISPLAY_LABEL,
            "remaining_seconds": round(rem, 2),
            "interval_seconds": step_s,
            "circuit_open": circuit_open,
        }

    def sync_latest_yaarwin(
        self,
        page_size: int = 20,
        page_no: int = 1,
        type_id: Optional[int] = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Fetch latest YaarWin results and persist idempotently with single-flight coalescing."""
        tid = int(type_id or self.yaarwin_type_id)
        now_mono = time.monotonic()
        with self._lock:
            if not force and self._sync_cache is not None and (now_mono - self._sync_cache_mono) < 3.0:
                cached = dict(self._sync_cache)
                cached["cache_hit"] = True
                return cached
            if self._circuit_open_until_mono > now_mono and not force:
                return {"success": False, "records_added": 0, "circuit_open": True, "error": "Circuit open"}
            if self._sync_inflight is not None:
                ev = self._sync_inflight
                leader = False
            else:
                ev = threading.Event()
                self._sync_inflight = ev
                leader = True

        if not leader:
            ev.wait(timeout=6.0)
            with self._lock:
                if self._sync_cache is not None:
                    c = dict(self._sync_cache)
                    c["coalesced"] = True
                    return c
            return {"success": False, "records_added": 0, "error": "Coalesced wait timeout"}

        try:
            raw_df = self._fetch_yaarwin_data(page_size=page_size, page_no=page_no, type_id=tid)
            ch = _CHANNEL_BY_TYPE_ID.get(tid, f"wingo_t{tid}")
            norm, _ = normalize_records(raw_df, default_channel_id=ch)
            clean, _, _ = validate_records(norm)
            saved = 0
            queued = False
            if not clean.empty:
                try:
                    saved = self._persist_to_database(raw_df=raw_df, clean_df=clean, source_type="yaarwin_live")
                except Exception as exc:
                    if is_duckdb_lock_error(exc):
                        self.queue.enqueue(
                            {"data": {"list": raw_df.to_dict(orient="records")}},
                            source_id="yaarwin_live",
                            channel_id=ch,
                        )
                        queued = True
                    else:
                        raise
            if not clean.empty:
                batch_rows = clean.tail(30).to_dict(orient="records")
                now_str = datetime.now(timezone.utc).strftime("%H:%M:%S")
                for r in batch_rows:
                    r.setdefault("fetch_time", now_str)
                    r.setdefault("source_used", "yaarwin_live")
                self._upsert_buffer_rows(batch_rows)

            res = {
                "success": True,
                "records_added": saved,
                "fetched": len(clean),
                "queued": queued,
                "latest_period": str(clean["period"].iloc[-1]) if not clean.empty else None,
                "circuit_open": False,
            }
            with self._lock:
                self._sync_cache = dict(res)
                self._sync_cache_mono = time.monotonic()
                self._last_fetch_time = datetime.now(timezone.utc)
                self._consecutive_failures = 0
                if saved > 0:
                    self._rounds_fetched_count += int(saved)
                if not clean.empty:
                    self._last_period = str(clean["period"].iloc[-1])
                listeners = list(self._listeners) if saved > 0 else []
            if listeners and not clean.empty:
                latest_dict = clean.iloc[-1].to_dict()
                for cb in listeners:
                    try:
                        cb(latest_dict)
                    except Exception:
                        pass
            return res
        except Exception as exc:
            with self._lock:
                self._consecutive_failures += 1
                self._circuit_open_until_mono = time.monotonic() + 30.0
            return {"success": False, "records_added": 0, "error": str(exc), "circuit_open": True}
        finally:
            with self._lock:
                self._sync_inflight = None
            ev.set()

    def _fetch_yaarwin_data(
        self,
        page_size: int = 20,
        page_no: int = 1,
        type_id: Optional[int] = None,
    ) -> pd.DataFrame:
        tid = int(type_id or self.yaarwin_type_id)
        now_utc = datetime.now(timezone.utc)
        payload = {
            "language": 0,
            "pageNo": int(page_no),
            "pageSize": int(page_size),
            "random": uuid.uuid4().hex,
            "timestamp": int(now_utc.timestamp()),
            "typeId": tid,
        }
        resp = self._post_yaarwin_api("GetNoaverageEmerdList", payload, timeout=10.0)
        if resp.get("code") not in (0, None):
            raise RuntimeError(f"YaarWin API error code={resp.get('code')}: {resp.get('msg')}")
        items = self._extract_records_from_json(resp)
        if not items:
            return pd.DataFrame(columns=["channel_id", "period", "timestamp", "number", "big_small", "colors"])

        ch = _CHANNEL_BY_TYPE_ID.get(tid, f"wingo_t{tid}")
        service_time_raw = resp.get("serviceNowTime") or (resp.get("data") or {}).get("serviceTime")
        env = build_timestamp_envelope(
            provider_event_time=service_time_raw or now_utc,
            server_response_time=service_time_raw,
            receipt_time=now_utc,
        )

        normalized_rows = []
        for it in items:
            period = str(it.get("issueNumber") or it.get("period") or "").strip()
            num_raw = it.get("number")
            if not period or num_raw is None:
                continue
            num = int(num_raw)
            col_raw = str(it.get("colour") or it.get("color") or it.get("colors") or "").strip().lower()
            col_norm = "|".join(t.strip() for t in col_raw.replace(",", "|").split("|") if t.strip()) if col_raw else "|".join(COLOURS_BY_NUMBER[num])
            row_ts = normalize_provider_timestamp_utc(it.get("serviceTime") or env.provider_event_time_utc)
            normalized_rows.append(
                {
                    "channel_id": ch,
                    "period": period,
                    "timestamp": row_ts.isoformat() if row_ts else env.provider_event_time_utc,
                    "number": num,
                    "big_small": BIG_SMALL_BY_NUMBER.get(num, "Small"),
                    "colors": col_norm,
                    "type_id": tid,
                    "premium": it.get("premium"),
                    "service_time": it.get("serviceTime") or service_time_raw,
                    "raw_json": json.dumps(it, default=str),
                }
            )
        return pd.DataFrame(normalized_rows)

    def _fetch_http_data(self, url: Optional[str] = None) -> pd.DataFrame:
        from operations.notifications import validate_external_url

        target = (url or self.source_url or "").strip()
        if not target:
            raise ValueError("HTTP mode requires a non-empty source_url.")
        if not validate_external_url(target, allow_localhost=True):
            raise ValueError(f"Blocked unsafe or unsupported HTTP feed URL: '{target}'")
        req = urllib.request.Request(target, headers={"User-Agent": "WinGoAnalytics/3.0"}, method="GET")
        ctx = ssl.create_default_context()
        try:
            with urllib.request.urlopen(req, timeout=10.0, context=ctx) as resp:
                raw_bytes = resp.read()
        except TypeError:
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                raw_bytes = resp.read()
        payload = json.loads(raw_bytes.decode("utf-8"))
        rows = self._extract_records_from_json(payload)
        return pd.DataFrame(rows)

    @staticmethod
    def _extract_records_from_json(payload: Any) -> list[dict[str, Any]]:
        if isinstance(payload, list):
            return [r for r in payload if isinstance(r, dict)]
        if isinstance(payload, dict):
            data = payload.get("data")
            if isinstance(data, dict) and isinstance(data.get("list"), list):
                return [r for r in data["list"] if isinstance(r, dict)]
            if isinstance(data, list):
                return [r for r in data if isinstance(r, dict)]
            for key in ("list", "records", "results", "items"):
                if isinstance(payload.get(key), list):
                    return [r for r in payload[key] if isinstance(r, dict)]
            if "issueNumber" in payload or "period" in payload:
                return [payload]
        return []

    # -----------------------------------------------------------------------
    # Cross-Channel, Backfill, Bulk Import & Persistence
    # -----------------------------------------------------------------------

    def fetch_cross_channel_snapshot(self) -> dict[int, int]:
        """Fetch latest page across YaarWin WinGo clocks (30s, 1m, 3m, 5m)."""
        counts: dict[int, int] = {}
        for tid in (30, 1, 2, 3):
            try:
                raw_df = self._fetch_yaarwin_data(page_size=20, page_no=1, type_id=tid)
                if not raw_df.empty:
                    ch = _CHANNEL_BY_TYPE_ID.get(tid, f"wingo_t{tid}")
                    norm, _ = normalize_records(raw_df, default_channel_id=ch)
                    clean, _, _ = validate_records(norm)
                    if not clean.empty:
                        counts[tid] = self._persist_to_database(
                            raw_df=raw_df,
                            clean_df=clean,
                            source_type="yaarwin_live",
                        )
            except Exception as exc:
                logger.debug("Cross-channel fetch notice typeId=%d: %s", tid, exc)
        return counts

    def bulk_import_yaarwin(
        self,
        pages: int = 10,
        page_size: int = 50,
        type_id: Optional[int] = None,
    ) -> dict[str, Any]:
        """Download historical YaarWin pages and idempotently save to DuckDB."""
        tid = int(type_id or self.yaarwin_type_id)
        ch = _CHANNEL_BY_TYPE_ID.get(tid, f"wingo_t{tid}")
        frames: list[pd.DataFrame] = []
        for pg in range(1, max(1, int(pages)) + 1):
            df = self._fetch_yaarwin_data(page_size=page_size, page_no=pg, type_id=tid)
            if df.empty:
                break
            frames.append(df)
        if not frames:
            return {"pages_fetched": 0, "rows_fetched": 0, "records_saved": 0}
        combined = pd.concat(frames, ignore_index=True)
        norm, _ = normalize_records(combined, default_channel_id=ch)
        clean, _, _ = validate_records(norm)
        saved = 0 if clean.empty else self._persist_to_database(
            raw_df=combined,
            clean_df=clean,
            source_type="yaarwin_bulk",
        )
        return {
            "pages_fetched": len(frames),
            "rows_fetched": len(combined),
            "records_saved": saved,
        }

    def backfill_missing_gaps(
        self,
        max_pages: int = 20,
        type_id: Optional[int] = None,
    ) -> dict[str, Any]:
        """Scan DB period gaps and backfill matching missing draws from YaarWin pages."""
        tid = int(type_id or self.yaarwin_type_id)
        ch = _CHANNEL_BY_TYPE_ID.get(tid, f"wingo_t{tid}")
        with scoped_connection(self.db_path, read_only=True, timeout=5.0) as conn:
            gaps = get_period_gaps(conn, channel_id=ch)
        missing_set: set[str] = set()
        for g in gaps:
            start_p = g.get("prior_period") or g.get("after_period") or g.get("prev_period")
            gap_len = int(g.get("missing_count") or 0)
            if start_p and 0 < gap_len <= 500:
                for step in range(1, gap_len + 1):
                    missing_set.add(self._advance_issue_str(str(start_p), step))

        saved_total = 0
        pages_scanned = 0
        for pg in range(1, max(1, int(max_pages)) + 1):
            pages_scanned += 1
            df = self._fetch_yaarwin_data(page_size=50, page_no=pg, type_id=tid)
            if df.empty:
                break
            norm, _ = normalize_records(df, default_channel_id=ch)
            clean, _, _ = validate_records(norm)
            if not clean.empty:
                saved = self._persist_to_database(raw_df=df, clean_df=clean, source_type="yaarwin_backfill")
                saved_total += saved
            if missing_set and set(df["period"].astype(str)).issuperset(missing_set):
                break
        return {
            "gaps_detected": len(gaps),
            "pages_scanned": pages_scanned,
            "records_saved": saved_total,
        }

    def auto_heal_period_gaps(self, max_pages: int = 3, min_interval_s: float = 120.0) -> dict[str, Any]:
        now_m = time.monotonic()
        with self._lock:
            if self._last_heal_mono is not None and (now_m - self._last_heal_mono) < min_interval_s:
                return {"skipped": True, "reason": "throttled"}
            self._last_heal_mono = now_m
        return self.backfill_missing_gaps(max_pages=max_pages)

    def _persist_to_database(
        self,
        *,
        raw_df: pd.DataFrame,
        clean_df: pd.DataFrame,
        source_type: str,
    ) -> int:
        if clean_df is None or clean_df.empty:
            return 0
        import_id = f"live_{source_type}_{uuid.uuid4().hex[:10]}"
        channel_id = str(clean_df["channel_id"].iloc[0]) if "channel_id" in clean_df.columns else "default"
        payload_sha = hashlib.sha256(clean_df.to_csv(index=False).encode("utf-8")).hexdigest()

        telemetry_rows = []
        if {"period", "raw_json"}.issubset(raw_df.columns):
            for _, r in raw_df.iterrows():
                telemetry_rows.append(
                    {
                        "period": r.get("period"),
                        "type_id": r.get("type_id", self.yaarwin_type_id),
                        "premium": r.get("premium"),
                        "service_time": r.get("service_time"),
                        "raw_json": r.get("raw_json"),
                        "source_id": source_type,
                    }
                )

        staged = None
        with scoped_connection(self.db_path, read_only=False, timeout=8.0) as conn:
            initialize_schema(conn)
            save_import_batch(
                conn,
                import_id=import_id,
                filename=f"live://{source_type}",
                rows_total=len(raw_df),
                rows_valid=len(clean_df),
                rows_excluded=max(0, len(raw_df) - len(clean_df)),
                source_type=source_type,
                channel_id=channel_id,
                payload_sha256=payload_sha,
            )
            save_raw_rows(conn, import_id=import_id, filename=f"live://{source_type}", raw_df=raw_df, channel_id=channel_id)
            rec_summary = save_records(conn, clean_df=clean_df, import_id=import_id)
            if telemetry_rows:
                save_round_telemetry(conn, telemetry_rows)
            if rec_summary.get("inserted", 0) > 0:
                staged = stage_live_parquet_snapshot(conn, db_path=self.db_path)

        if staged is not None:
            commit_staged_parquet(staged)
        invalidate_db_watermark(self.db_path)
        self._mark_periods_persisted(clean_df["period"].astype(str).tolist())
        return int(rec_summary.get("inserted", 0))

    def _target_channel_id(self) -> Optional[str]:
        if self.mode == "yaarwin":
            return _CHANNEL_BY_TYPE_ID.get(self.yaarwin_type_id, f"wingo_t{self.yaarwin_type_id}")
        return None

    def warm_buffer_from_db(self, limit: int = 120) -> int:
        if not self.db_path.exists():
            return 0
        target_ch = self._target_channel_id()
        with scoped_connection(self.db_path, read_only=True, timeout=5.0) as conn:
            df = load_all_records(conn, channel_id=target_ch)
            if df.empty and target_ch is not None:
                df = load_all_records(conn)
        if df.empty:
            return 0
        if "timestamp" not in df.columns and "event_time_utc" in df.columns:
            df = df.copy()
            df["timestamp"] = df["event_time_utc"]
        tail = df.tail(max(1, int(limit)))
        rows = tail.to_dict(orient="records")
        for r in rows:
            r.setdefault("source_used", "duckdb")
        with self._lock:
            self._buffer.clear()
        self._upsert_buffer_rows(rows)
        with self._lock:
            if self._buffer:
                self._last_period = str(self._buffer[-1].get("period", ""))
        self._mark_periods_persisted([str(r.get("period", "")) for r in rows])
        return len(rows)

    def get_live_recent_rounds(self, n: int = 20) -> list[dict[str, Any]]:
        """Return latest *n* deduplicated rounds across DuckDB/Parquet snapshot and local ring buffer."""
        limit = max(1, int(n))
        target_ch = self._target_channel_id()
        if self.db_path.exists():
            try:
                df = load_records_decoupled("all", db_path=self.db_path, channel_id=target_ch, timeout=1.5)
                if df.empty and target_ch is not None:
                    df = load_records_decoupled("all", db_path=self.db_path, timeout=1.5)
                if not df.empty:
                    if "timestamp" not in df.columns and "event_time_utc" in df.columns:
                        df = df.copy()
                        df["timestamp"] = df["event_time_utc"]
                    tail_rows = df.tail(max(limit, 60)).to_dict(orient="records")
                    if tail_rows:
                        latest_db_period = str(tail_rows[-1].get("period", ""))
                        with self._lock:
                            buf_last = str(self._buffer[-1].get("period", "")) if self._buffer else ""
                        if latest_db_period != buf_last:
                            self._upsert_buffer_rows(tail_rows)
            except Exception as exc:
                logger.debug("Live rounds DB sync notice: %s", exc)

        with self._lock:
            if len(self._buffer) >= limit:
                return list(self._buffer)[-limit:]
            elif self._buffer:
                return list(self._buffer)
        return []

    def get_external_poller_activity(self, within_seconds: float = 45.0) -> Optional[dict[str, Any]]:
        """Detect recent live imports written by an external poller process (e.g. run_poller.py)."""
        if not self.db_path.exists():
            return None
        try:
            with scoped_connection(self.db_path, read_only=True, timeout=2.0) as conn:
                rows = conn.execute(
                    """
                    SELECT source_type, channel_id, imported_at
                    FROM import_batches
                    WHERE source_type IN ('yaarwin_live', 'http_live')
                    ORDER BY imported_at DESC
                    LIMIT 1
                    """
                ).fetchall()
                row = rows[0] if rows else None
            if not row or row[2] is None:
                return None
            # imported_at is persisted using Python local naive datetime or UTC; check delta against both safely
            imp_dt = row[2]
            if getattr(imp_dt, "tzinfo", None) is None:
                age_local = abs((datetime.now() - imp_dt).total_seconds())
                age_utc = abs((datetime.now(timezone.utc).replace(tzinfo=None) - imp_dt).total_seconds())
                age_s = min(age_local, age_utc)
            else:
                age_s = abs((datetime.now(timezone.utc) - imp_dt).total_seconds())
            if age_s <= within_seconds:
                return {"source_type": str(row[0]), "channel_id": str(row[1]), "age_seconds": round(age_s, 1)}
        except Exception:
            return None
        return None

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            rem_s = None
            if self._next_fetch_time is not None and self._is_running:
                rem_s = max(0.0, (self._next_fetch_time - datetime.now(timezone.utc)).total_seconds())
            wm = get_db_watermark(self.db_path) if self.db_path.exists() else (0, "")
            return {
                "session_id": self._session_id,
                "is_running": self.is_running(),
                "is_paused": self.is_paused(),
                "mode": self.mode,
                "interval": self.interval,
                "yaarwin_type_id": self.yaarwin_type_id,
                "db_path": str(self.db_path),
                "last_fetch_time": self._last_fetch_time.isoformat() if self._last_fetch_time else None,
                "next_fetch_time": self._next_fetch_time.isoformat() if self._next_fetch_time else None,
                "remaining_seconds": round(rem_s, 1) if rem_s is not None else None,
                "last_period": self._last_period,
                "rounds_fetched_count": self._rounds_fetched_count,
                "consecutive_failures": self._consecutive_failures,
                "last_error": self._last_error,
                "buffer_size": len(self._buffer),
                "db_watermark_count": int(wm[0]) if wm else 0,
                "queue": self.queue.get_metrics(),
                "sources": self.source_manager.get_status(),
                "websocket": self.ws_client.get_status(),
                "time_calibration": self.time_service.get_snapshot().to_dict(),
            }

    def get_recent_rounds(self, n: int = 20) -> list[dict[str, Any]]:
        return self.get_live_recent_rounds(n)

    def add_listener(self, callback: Callable[[dict[str, Any]], None]) -> None:
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def remove_listener(self, callback: Callable[[dict[str, Any]], None]) -> None:
        with self._lock:
            if callback in self._listeners:
                self._listeners.remove(callback)


_GLOBAL_FETCHER: Optional[WinGoDataFetcher] = None
_FETCHERS_BY_DB: dict[Path, WinGoDataFetcher] = {}
_GLOBAL_FETCHER_LOCK = threading.Lock()


def get_fetcher(**kwargs: Any) -> WinGoDataFetcher:
    """Return process-wide singleton WinGoDataFetcher keyed by resolved db_path."""
    global _GLOBAL_FETCHER
    from database.connection import get_db_path
    req_db = kwargs.get("db_path")
    target_db = Path(req_db).resolve() if req_db is not None else get_db_path().resolve()
    with _GLOBAL_FETCHER_LOCK:
        inst = _FETCHERS_BY_DB.get(target_db)
        if inst is None:
            inst = WinGoDataFetcher(**kwargs)
            _FETCHERS_BY_DB[target_db] = inst
        if req_db is None or _GLOBAL_FETCHER is None:
            _GLOBAL_FETCHER = inst
        return inst


def _stop_all_fetchers_atexit() -> None:
    with _GLOBAL_FETCHER_LOCK:
        fetchers = list(_FETCHERS_BY_DB.values())
    for ft in fetchers:
        try:
            ft.stop()
        except Exception:
            pass


atexit.register(_stop_all_fetchers_atexit)
