"""DuckDB connection management for WinGo Analytics.

Provides fail-closed, cross-process coordinated DuckDB access on Windows and POSIX
so multiple Streamlit tabs, CLI research jobs, and tests can access
``data/database/wingo.duckdb`` safely without file-lock corruption or lock bypasses.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import threading
import time
from typing import Any, Iterator, Optional

import duckdb

_logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Project-root-relative database path
# ---------------------------------------------------------------------------
_PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
_DB_DIR: Path = _PROJECT_ROOT / "data" / "database"
_DB_PATH: Path = _DB_DIR / "wingo.duckdb"

_IN_PROC_LOCKS_GUARD = threading.Lock()
_IN_PROC_LOCKS: dict[str, threading.RLock] = {}
_THREAD_LOCAL = threading.local()
_WATERMARK_LOCK = threading.Lock()
_WATERMARK_CACHE: dict[str, tuple[float, tuple[int, str, str], dict[str, tuple[int, str, str]]]] = {}


def _get_proc_lock(lock_key: str) -> threading.RLock:
    with _IN_PROC_LOCKS_GUARD:
        lk = _IN_PROC_LOCKS.get(lock_key)
        if lk is None:
            lk = threading.RLock()
            _IN_PROC_LOCKS[lock_key] = lk
        return lk


def is_duckdb_lock_error(exc: BaseException) -> bool:
    """Return True if *exc* represents an OS/DuckDB file-lock contention error."""
    msg = str(exc).lower()
    return (
        isinstance(exc, (PermissionError, TimeoutError))
        or "being used by another process" in msg
        or "cannot open file" in msg
        or "could not set lock on file" in msg
        or "conflicting lock is held" in msg
        or "database is locked" in msg
        or "can't open a connection" in msg
        or "different configuration" in msg
    )


def _acquire_ipc_lock(lock_path: Path, timeout: float = 8.0) -> int:
    """Acquire an advisory inter-process byte lock cleanly or fail closed with TimeoutError."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + max(0.05, float(timeout))
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
    try:
        os.lseek(fd, 0, os.SEEK_END)
        if os.lseek(fd, 0, os.SEEK_CUR) == 0:
            os.write(fd, b"0")
        while True:
            try:
                if os.name == "nt":
                    import msvcrt

                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return fd
            except OSError as exc:
                if time.monotonic() >= deadline:
                    try:
                        os.close(fd)
                    except OSError as close_exc:
                        _logger.debug("Ignored close error on lock FD '%s': %s", lock_path, close_exc)
                    raise TimeoutError(
                        f"Timed out acquiring DuckDB IPC lock '{lock_path}' after {timeout:.2f}s"
                    ) from exc
                time.sleep(0.03 + random.uniform(0.0, 0.03))
    except TimeoutError:
        raise
    except OSError as exc:
        try:
            os.close(fd)
        except OSError as close_exc:
            _logger.debug("Ignored close error on lock FD '%s': %s", lock_path, close_exc)
        raise RuntimeError(f"Failed acquiring DuckDB IPC lock '{lock_path}': {exc}") from exc
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        raise


def _release_ipc_lock(fd: Optional[int]) -> None:
    """Release and close an advisory inter-process lock file descriptor."""
    if fd is None:
        return
    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError as exc:
        _logger.debug("Ignored unlock error on IPC FD %s: %s", fd, exc)
    finally:
        try:
            os.close(fd)
        except OSError as exc:
            _logger.debug("Ignored close error on IPC FD %s: %s", fd, exc)


def _resolve_target_path(db_path: Optional[str | Path]) -> Path:
    """Resolve explicit path or default workspace database path."""
    if db_path is None:
        return get_db_path()
    raw = str(db_path).strip()
    if raw == ":memory:":
        return Path(":memory:")
    return Path(raw).resolve()


def _connect_with_retry(
    target_path: Path,
    *,
    read_only: bool = False,
    timeout: float = 8.0,
    allow_rw_fallback: bool = True,
) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB connection with bounded retry backoff on transient OS file locks."""
    if str(target_path) != ":memory:" and not read_only:
        target_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + max(0.1, float(timeout))
    delay = 0.04
    last_exc: Optional[Exception] = None
    while True:
        try:
            if read_only and str(target_path) != ":memory:":
                try:
                    return duckdb.connect(str(target_path), read_only=True)
                except duckdb.ConnectionException as conn_exc:
                    if "different configuration" in str(conn_exc).lower():
                        if allow_rw_fallback:
                            # Same-process writer already holds target open RW; satisfy read via RW.
                            return duckdb.connect(str(target_path), read_only=False)
                        raise
                    raise
            return duckdb.connect(str(target_path))
        except Exception as exc:
            last_exc = exc
            if (
                read_only
                and not allow_rw_fallback
                and isinstance(exc, duckdb.ConnectionException)
                and "different configuration" in str(exc).lower()
            ):
                raise
            if not is_duckdb_lock_error(exc) or time.monotonic() >= deadline:
                raise
            time.sleep(min(delay, max(0.02, deadline - time.monotonic())))
            delay = min(0.25, delay * 1.45)
    raise last_exc  # pragma: no cover


def _held_locks_map() -> dict[str, int]:
    held = getattr(_THREAD_LOCAL, "held_locks", None)
    if held is None:
        held = {}
        _THREAD_LOCAL.held_locks = held
    return held


@contextmanager
def ipc_lock(
    db_path: Optional[str | Path] = None,
    *,
    timeout: float = 8.0,
) -> Iterator[None]:
    """Acquire the thread + cross-process IPC lock cleanly (re-entrant per thread)."""
    target = _resolve_target_path(db_path)
    if str(target) == ":memory:":
        yield
        return
    lock_path = target.with_name(f"{target.name}.ipc_lock")
    lock_key = str(lock_path)
    with _get_proc_lock(lock_key):
        held = _held_locks_map()
        depth = held.get(lock_key, 0)
        ipc_fd = _acquire_ipc_lock(lock_path, timeout=timeout) if depth == 0 else None
        held[lock_key] = depth + 1
        try:
            yield
        finally:
            remaining = held.get(lock_key, 1) - 1
            if remaining <= 0:
                held.pop(lock_key, None)
            else:
                held[lock_key] = remaining
            _release_ipc_lock(ipc_fd)


@contextmanager
def scoped_connection(
    db_path: Optional[str | Path] = None,
    *,
    read_only: bool = False,
    timeout: float = 8.0,
) -> Iterator[duckdb.DuckDBPyConnection]:
    """Yield a fail-closed DuckDB connection, acquiring advisory write lock only for mutating connections."""
    target = _resolve_target_path(db_path)
    is_mem = str(target) == ":memory:"
    if read_only and not is_mem and not target.exists():
        raise FileNotFoundError(f"DuckDB file does not exist: {target}")

    if is_mem:
        conn: Optional[duckdb.DuckDBPyConnection] = None
        try:
            conn = _connect_with_retry(target, read_only=False, timeout=timeout)
            yield conn
        finally:
            if conn is not None:
                try:
                    conn.close()
                except duckdb.Error as exc:
                    _logger.warning("Failed closing DuckDB connection for '%s': %s", target, exc)
        return

    if read_only:
        conn = None
        try:
            conn = _connect_with_retry(target, read_only=True, timeout=timeout, allow_rw_fallback=False)
        except duckdb.ConnectionException as exc:
            if "different configuration" not in str(exc).lower():
                raise
        else:
            try:
                yield conn
            finally:
                try:
                    conn.close()
                except duckdb.Error as close_exc:
                    _logger.warning("Failed closing DuckDB connection for '%s': %s", target, close_exc)
            return

    # Mutating connections (and read_only fallback on same-process RW handle) serialize via IPC lock.
    with ipc_lock(target, timeout=timeout):
        conn = None
        try:
            conn = _connect_with_retry(target, read_only=False, timeout=timeout)
            yield conn
        finally:
            if conn is not None:
                try:
                    conn.close()
                except duckdb.Error as exc:
                    _logger.warning("Failed closing DuckDB connection for '%s': %s", target, exc)


def get_db_path() -> Path:
    """Return the active DuckDB path, honoring WINGO_DB_PATH when set."""
    env_override = os.environ.get("WINGO_DB_PATH", "").strip()
    if env_override:
        return Path(env_override).resolve()
    return _DB_PATH


def get_live_parquet_path(db_path: Optional[str | Path] = None) -> Optional[Path]:
    """Return the decoupled read-only Parquet snapshot path matching *db_path*."""
    target = _resolve_target_path(db_path)
    if str(target) == ":memory:":
        return None
    return target.with_name(f"{target.stem}_live.parquet")


def get_snapshot_manifest_path(db_path: Optional[str | Path] = None) -> Optional[Path]:
    """Return the JSON manifest path matching the decoupled Parquet snapshot."""
    target = _resolve_target_path(db_path)
    if str(target) == ":memory:":
        return None
    return target.with_name(f"{target.stem}_snapshot_manifest.json")


def read_snapshot_manifest(db_path: Optional[str | Path] = None) -> Optional[dict[str, Any]]:
    """Read and parse the atomic Parquet snapshot manifest if present and valid."""
    manifest_path = get_snapshot_manifest_path(db_path)
    if manifest_path is None or not manifest_path.exists():
        return None
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else None
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        _logger.warning("Failed parsing snapshot manifest '%s': %s", manifest_path, exc)
        return None


def invalidate_db_watermark(db_path: Optional[str | Path] = None) -> None:
    """Invalidate cached DB watermark immediately after any write or delete."""
    target = str(_resolve_target_path(db_path))
    with _WATERMARK_LOCK:
        _WATERMARK_CACHE.pop(target, None)


def _fetch_per_channel_watermarks(conn: duckdb.DuckDBPyConnection) -> dict[str, tuple[int, str, str]]:
    """Compute `(count, max_period, digest)` watermark tuples per `channel_id`."""
    cols = {str(r[1]).lower() for r in conn.execute("PRAGMA table_info('records')").fetchall()}
    if "channel_id" in cols and "event_time_utc" in cols and "colors" in cols:
        rows = conn.execute(
            """
            SELECT
                channel_id,
                COUNT(*) AS cnt,
                COALESCE(MAX(period), '') AS max_p,
                CAST(COALESCE(BIT_XOR(HASH(
                    period,
                    number,
                    COALESCE(big_small, ''),
                    COALESCE(colors, ''),
                    COALESCE(CAST(event_time_utc AS VARCHAR), '')
                )), 0) AS VARCHAR) AS digest
            FROM records
            GROUP BY channel_id
            ORDER BY channel_id ASC
            """
        ).fetchall()
        return {str(r[0]): (int(r[1] or 0), str(r[2] or ""), str(r[3] or "0")) for r in rows}

    rows = conn.execute("SELECT COUNT(*), COALESCE(MAX(period), '') FROM records").fetchall()
    row = rows[0] if rows else None
    cnt = int(row[0] or 0) if row else 0
    max_p = str(row[1] or "") if row else ""
    return {"default": (cnt, max_p, f"legacy_{cnt}_{max_p}")} if cnt > 0 else {}


def _build_watermark_signature(per_channel: dict[str, tuple[int, str, str]]) -> str:
    if not per_channel:
        return ""
    canonical = {
        ch: {"count": v[0], "max_period": v[1], "digest": v[2]}
        for ch, v in sorted(per_channel.items())
    }
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode("utf-8")).hexdigest()[:32]


def get_channel_watermarks(
    db_path: Optional[str | Path] = None,
    ttl_seconds: float = 1.0,
    timeout: float = 3.0,
) -> dict[str, tuple[int, str, str]]:
    """Return read-only `{channel_id: (count, max_period, digest)}` watermarks."""
    target = _resolve_target_path(db_path)
    target_key = str(target)
    now_mono = time.monotonic()
    with _WATERMARK_LOCK:
        cached = _WATERMARK_CACHE.get(target_key)
        if cached is not None and (now_mono - cached[0]) < max(0.0, float(ttl_seconds)):
            return dict(cached[2])

    if target_key != ":memory:" and not target.exists():
        return {}

    per_channel: dict[str, tuple[int, str, str]] = {}
    watermark = (0, "", target_key)
    try:
        with scoped_connection(target, read_only=True, timeout=timeout) as conn:
            tbl_rows = conn.execute(
                "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'records'"
            ).fetchall()
            has_tbl = tbl_rows[0] if tbl_rows else None
            if has_tbl and has_tbl[0] > 0:
                per_channel = _fetch_per_channel_watermarks(conn)
                total_cnt = sum(v[0] for v in per_channel.values())
                sig = _build_watermark_signature(per_channel)
                watermark = (int(total_cnt), sig, target_key)
    except (duckdb.Error, OSError, TimeoutError, RuntimeError) as exc:
        _logger.debug("DuckDB busy while reading watermark for '%s'; consulting snapshot manifest: %s", target, exc)
        manifest = read_snapshot_manifest(target)
        if manifest is not None and isinstance(manifest.get("channel_watermarks"), dict):
            return {
                str(ch): (int(v.get("count", 0)), str(v.get("max_period", "")), str(v.get("digest", "")))
                for ch, v in manifest["channel_watermarks"].items()
                if isinstance(v, dict)
            }
        with _WATERMARK_LOCK:
            stale = _WATERMARK_CACHE.get(target_key)
            if stale is not None:
                return dict(stale[2])
        return per_channel

    with _WATERMARK_LOCK:
        _WATERMARK_CACHE[target_key] = (time.monotonic(), watermark, dict(per_channel))
    return per_channel


def get_db_watermark(
    db_path: Optional[str | Path] = None,
    ttl_seconds: float = 1.0,
    timeout: float = 3.0,
) -> tuple[int, str, str]:
    """Return read-only ``(total_count, per_channel_watermark_sig, resolved_db_path)`` watermark.

    Uses per-channel ``(count, max_period, digest)`` digests so higher-lexicographic
    periods in one channel (e.g. ``SYNTH-0001000``) never mask edits in another
    channel (e.g. ``wingo_30s``).
    """
    target = _resolve_target_path(db_path)
    target_key = str(target)
    now_mono = time.monotonic()
    with _WATERMARK_LOCK:
        cached = _WATERMARK_CACHE.get(target_key)
        if cached is not None and (now_mono - cached[0]) < max(0.0, float(ttl_seconds)):
            return cached[1]

    if target_key != ":memory:" and not target.exists():
        return (0, "", target_key)

    per_channel = get_channel_watermarks(target, ttl_seconds=ttl_seconds, timeout=timeout)
    with _WATERMARK_LOCK:
        cached_after = _WATERMARK_CACHE.get(target_key)
        if cached_after is not None and (time.monotonic() - cached_after[0]) < max(0.0, float(ttl_seconds)):
            return cached_after[1]

    manifest = read_snapshot_manifest(target)
    if manifest is not None and not per_channel:
        sig = str(manifest.get("watermark_sig") or manifest.get("max_period", "") or "")
        return (int(manifest.get("row_count", 0) or 0), sig, target_key)

    total_cnt = sum(v[0] for v in per_channel.values())
    return (int(total_cnt), _build_watermark_signature(per_channel), target_key)


def checkpoint_db(db_path: Optional[str | Path] = None, timeout: float = 8.0) -> bool:
    """Execute CHECKPOINT command on DuckDB database to flush write-ahead log (WAL).

    Ensures WAL size stays small, preventing disk bloat and accelerating reads.
    """
    target = _resolve_target_path(db_path)
    if str(target) == ":memory:" or not target.exists():
        return True
    try:
        with scoped_connection(target, read_only=False, timeout=timeout) as conn:
            conn.execute("CHECKPOINT")
        invalidate_db_watermark(target)
        _logger.debug("Successfully executed DuckDB CHECKPOINT on %s", target)
        return True
    except Exception as exc:
        _logger.warning("DuckDB CHECKPOINT on %s skipped/failed: %s", target, exc)
        return False

