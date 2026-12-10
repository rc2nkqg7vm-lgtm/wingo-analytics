"""SQLite WAL-backed Persistent Bounded Ingestion Queue with Backpressure & Crash Recovery.

Survives Streamlit session resets and process restarts:
- Bounded by both ``max_items`` and ``max_age_seconds``.
- Supports ``drop_oldest`` (ring-buffer style) and ``reject_new`` backpressure policies.
- Uses visibility leases on dequeue so unacknowledged batches automatically recover after crashes.
- Moves poison batches exceeding ``max_retries`` into ``dead_letter_items`` without blocking.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Optional
import uuid

_DEFAULT_QUEUE_DB = Path(__file__).resolve().parent.parent / "data" / "queue" / "ingestion_queue.db"


@dataclass(frozen=True)
class QueuedEnvelope:
    queue_id: str
    source_id: str
    channel_id: str
    correlation_id: str
    created_at_epoch: float
    attempts: int
    payload: dict[str, Any]


@dataclass(frozen=True)
class EnqueueResult:
    accepted: bool
    queue_id: Optional[str]
    evicted_count: int
    depth: int
    reason: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PersistentBoundedQueue:
    """Thread-safe, crash-resilient persistent FIFO queue bounded by capacity and age."""

    def __init__(
        self,
        db_path: Optional[str | Path] = None,
        *,
        max_items: int = 10_000,
        max_age_seconds: float = 86_400.0,
        overflow_policy: str = "drop_oldest",
    ) -> None:
        if overflow_policy not in {"drop_oldest", "reject_new"}:
            raise ValueError("overflow_policy must be 'drop_oldest' or 'reject_new'")
        self._db_path = Path(db_path) if db_path is not None else _DEFAULT_QUEUE_DB
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._max_items = max(1, int(max_items))
        self._max_age_seconds = max(1.0, float(max_age_seconds))
        self._overflow_policy = overflow_policy
        self._lock = threading.RLock()
        self._stats = {
            "accepted_total": 0,
            "rejected_total": 0,
            "evicted_oldest_total": 0,
            "expired_total": 0,
            "acked_total": 0,
            "dead_lettered_total": 0,
        }
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), timeout=10.0, isolation_level=None)
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS queue_items (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    queue_id TEXT UNIQUE NOT NULL,
                    source_id TEXT NOT NULL,
                    channel_id TEXT NOT NULL,
                    correlation_id TEXT NOT NULL,
                    created_at_epoch REAL NOT NULL,
                    lease_until_epoch REAL NOT NULL DEFAULT 0.0,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_queue_ready ON queue_items(lease_until_epoch, seq_id)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dead_letter_items (
                    queue_id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL,
                    channel_id TEXT NOT NULL,
                    correlation_id TEXT NOT NULL,
                    created_at_epoch REAL NOT NULL,
                    failed_at_epoch REAL NOT NULL,
                    attempts INTEGER NOT NULL,
                    last_error TEXT,
                    payload_json TEXT NOT NULL
                )
                """
            )

    def _prune_expired_locked(self, conn: sqlite3.Connection, now_epoch: float) -> int:
        cutoff = now_epoch - self._max_age_seconds
        cur = conn.execute(
            "DELETE FROM queue_items WHERE created_at_epoch < ?",
            (cutoff,),
        )
        expired = int(cur.rowcount or 0)
        if expired > 0:
            self._stats["expired_total"] += expired
        return expired

    def enqueue(
        self,
        payload: dict[str, Any],
        *,
        source_id: str = "yaarwin_30s_primary",
        channel_id: str = "wingo_30s",
        correlation_id: Optional[str] = None,
    ) -> EnqueueResult:
        """Persist *payload* with backpressure control; survives worker/dashboard restarts."""
        now_epoch = time.time()
        qid = uuid.uuid4().hex
        cid = correlation_id or qid[:12]
        encoded = json.dumps(payload, default=str, separators=(",", ":"))

        with self._lock, closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                self._prune_expired_locked(conn, now_epoch)
                depth = int(conn.execute("SELECT COUNT(*) FROM queue_items").fetchone()[0])
                evicted = 0
                if depth >= self._max_items:
                    if self._overflow_policy == "reject_new":
                        if conn.in_transaction:
                            conn.execute("ROLLBACK;")
                        self._stats["rejected_total"] += 1
                        return EnqueueResult(
                            accepted=False,
                            queue_id=None,
                            evicted_count=0,
                            depth=depth,
                            reason=f"Queue full ({depth}/{self._max_items}) under policy reject_new",
                        )
                    excess = (depth - self._max_items) + 1
                    cur = conn.execute(
                        """
                        DELETE FROM queue_items
                        WHERE seq_id IN (
                            SELECT seq_id FROM queue_items ORDER BY seq_id ASC LIMIT ?
                        )
                        """,
                        (excess,),
                    )
                    evicted = int(cur.rowcount or 0)
                    self._stats["evicted_oldest_total"] += evicted

                conn.execute(
                    """
                    INSERT INTO queue_items
                        (queue_id, source_id, channel_id, correlation_id, created_at_epoch, lease_until_epoch, attempts, payload_json)
                    VALUES (?, ?, ?, ?, ?, 0.0, 0, ?)
                    """,
                    (qid, str(source_id), str(channel_id), str(cid), now_epoch, encoded),
                )
                new_depth = int(conn.execute("SELECT COUNT(*) FROM queue_items").fetchone()[0])
                conn.execute("COMMIT;")
                self._stats["accepted_total"] += 1
                return EnqueueResult(
                    accepted=True,
                    queue_id=qid,
                    evicted_count=evicted,
                    depth=new_depth,
                    reason="dropped_oldest" if evicted > 0 else None,
                )
            except Exception:
                if conn.in_transaction:
                    try:
                        conn.execute("ROLLBACK;")
                    except sqlite3.Error:
                        pass
                raise

    def dequeue_batch(self, limit: int = 32, lease_seconds: float = 30.0) -> list[QueuedEnvelope]:
        """Claim up to *limit* ready items (or expired-lease items) for atomic processing."""
        now_epoch = time.time()
        lease_until = now_epoch + max(1.0, float(lease_seconds))
        take = max(1, int(limit))
        max_poison_attempts = 10

        with self._lock, closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                self._prune_expired_locked(conn, now_epoch)
                # Move zombie poison-pill items (e.g. from repeated worker crashes) to dead-letter storage
                poison_rows = conn.execute(
                    """
                    SELECT queue_id, source_id, channel_id, correlation_id, created_at_epoch, attempts, last_error, payload_json
                    FROM queue_items
                    WHERE lease_until_epoch <= ? AND attempts >= ?
                    """,
                    (now_epoch, max_poison_attempts),
                ).fetchall()
                for pqid, psrc, pch, pcid, pcreated, pattempts, perr, ppjson in poison_rows:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO dead_letter_items
                            (queue_id, source_id, channel_id, correlation_id, created_at_epoch, failed_at_epoch, attempts, last_error, payload_json)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (pqid, psrc, pch, pcid, pcreated, now_epoch, pattempts, perr or "max_lease_attempts_exceeded", ppjson),
                    )
                    conn.execute("DELETE FROM queue_items WHERE queue_id = ?", (pqid,))
                    self._stats["dead_lettered_total"] += 1

                rows = conn.execute(
                    """
                    SELECT queue_id, source_id, channel_id, correlation_id, created_at_epoch, attempts, payload_json
                    FROM queue_items
                    WHERE lease_until_epoch <= ?
                    ORDER BY seq_id ASC
                    LIMIT ?
                    """,
                    (now_epoch, take),
                ).fetchall()
                if not rows:
                    conn.execute("COMMIT;")
                    return []

                qids = [r[0] for r in rows]
                for idx in range(0, len(qids), 400):
                    chunk = qids[idx : idx + 400]
                    placeholders = ",".join("?" for _ in chunk)
                    conn.execute(
                        f"""
                        UPDATE queue_items
                        SET lease_until_epoch = ?, attempts = attempts + 1
                        WHERE queue_id IN ({placeholders})
                        """,
                        [lease_until, *chunk],
                    )
                conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    try:
                        conn.execute("ROLLBACK;")
                    except sqlite3.Error:
                        pass
                raise

        out: list[QueuedEnvelope] = []
        for qid, src, ch, cid, created_at, attempts, pjson in rows:
            try:
                decoded = json.loads(pjson)
            except Exception as json_exc:
                self.nack(str(qid), error=f"corrupt_payload_json:{json_exc}", max_retries=1)
                continue
            out.append(
                QueuedEnvelope(
                    queue_id=str(qid),
                    source_id=str(src),
                    channel_id=str(ch),
                    correlation_id=str(cid),
                    created_at_epoch=float(created_at),
                    attempts=int(attempts) + 1,
                    payload=decoded,
                )
            )
        return out

    def ack(self, queue_ids: list[str] | str) -> int:
        ids = [queue_ids] if isinstance(queue_ids, str) else list(queue_ids)
        if not ids:
            return 0
        removed = 0
        with self._lock, closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                for idx in range(0, len(ids), 400):
                    chunk = ids[idx : idx + 400]
                    placeholders = ",".join("?" for _ in chunk)
                    cur = conn.execute(
                        f"DELETE FROM queue_items WHERE queue_id IN ({placeholders})",
                        chunk,
                    )
                    removed += int(cur.rowcount or 0)
                conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    try:
                        conn.execute("ROLLBACK;")
                    except sqlite3.Error:
                        pass
                raise
            self._stats["acked_total"] += removed
            return removed

    def nack(self, queue_id: str, *, error: str = "", max_retries: int = 5) -> str:
        """Release lease for retry, or move item to dead-letter storage if retries exhausted."""
        now_epoch = time.time()
        with self._lock, closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                row = conn.execute(
                    """
                    SELECT queue_id, source_id, channel_id, correlation_id, created_at_epoch, attempts, payload_json
                    FROM queue_items WHERE queue_id = ?
                    """,
                    (queue_id,),
                ).fetchone()
                if row is None:
                    conn.execute("COMMIT;")
                    return "missing"
                _, src, ch, cid, created_at, attempts, pjson = row
                if int(attempts) >= max(1, int(max_retries)):
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO dead_letter_items
                            (queue_id, source_id, channel_id, correlation_id, created_at_epoch, failed_at_epoch, attempts, last_error, payload_json)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (queue_id, src, ch, cid, created_at, now_epoch, attempts, error[:500], pjson),
                    )
                    conn.execute("DELETE FROM queue_items WHERE queue_id = ?", (queue_id,))
                    conn.execute("COMMIT;")
                    self._stats["dead_lettered_total"] += 1
                    return "dead_lettered"
                conn.execute(
                    "UPDATE queue_items SET lease_until_epoch = 0.0, last_error = ? WHERE queue_id = ?",
                    (error[:500], queue_id),
                )
                conn.execute("COMMIT;")
                return "requeued"
            except Exception:
                if conn.in_transaction:
                    try:
                        conn.execute("ROLLBACK;")
                    except sqlite3.Error:
                        pass
                raise

    def get_metrics(self) -> dict[str, Any]:
        now_epoch = time.time()
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*),
                    SUM(CASE WHEN lease_until_epoch > ? THEN 1 ELSE 0 END),
                    MIN(created_at_epoch)
                FROM queue_items
                """,
                (now_epoch,),
            ).fetchone()
            dl_count = int(conn.execute("SELECT COUNT(*) FROM dead_letter_items").fetchone()[0])

        depth = int(row[0] or 0)
        in_flight = int(row[1] or 0)
        oldest_epoch = row[2]
        oldest_age_s = round(max(0.0, now_epoch - float(oldest_epoch)), 2) if oldest_epoch is not None else 0.0
        util_pct = round(100.0 * depth / float(self._max_items), 2)
        return {
            "db_path": str(self._db_path),
            "depth": depth,
            "in_flight": in_flight,
            "dead_letter_count": dl_count,
            "max_items": self._max_items,
            "max_age_seconds": self._max_age_seconds,
            "overflow_policy": self._overflow_policy,
            "utilization_pct": util_pct,
            "backpressure_active": depth >= int(0.85 * self._max_items),
            "oldest_age_seconds": oldest_age_s,
            **self._stats,
        }

    def list_dead_letters(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT queue_id, source_id, channel_id, correlation_id, failed_at_epoch, attempts, last_error
                FROM dead_letter_items
                ORDER BY failed_at_epoch DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        return [
            {
                "queue_id": r[0],
                "source_id": r[1],
                "channel_id": r[2],
                "correlation_id": r[3],
                "failed_at_epoch": r[4],
                "attempts": r[5],
                "last_error": r[6],
            }
            for r in rows
        ]
