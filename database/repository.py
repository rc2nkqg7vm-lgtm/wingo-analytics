"""Data-access layer (repository) for WinGo Analytics.

All public functions accept an open ``duckdb.DuckDBPyConnection`` (except
``load_records_decoupled`` which manages short-lived scoped connections and
verified Parquet snapshots) and enforce strict ``channel_id`` isolation,
revision auditing, and SHA-256 + ``tx_seq`` snapshot integrity.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import threading
import time
import uuid
from typing import Any, Optional, Sequence

import duckdb
import pandas as pd

from core.temporal import (
    extract_period_counter,
    order_records_chronologically,
    parse_yaarwin_period,
    sort_key_for_period,
    yaarwin_period_distance,
)
from database.connection import (
    _build_watermark_signature,
    _fetch_per_channel_watermarks,
    get_db_path,
    ipc_lock,
)
from database.schema import SCHEMA_VERSION

_logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _table_exists(conn: duckdb.DuckDBPyConnection, table_name: str) -> bool:
    """Return True if *table_name* exists in the default schema."""
    try:
        rows = conn.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?",
            [table_name],
        ).fetchall()
        row = rows[0] if rows else None
        return bool(row and row[0] > 0)
    except duckdb.Error as exc:
        _logger.warning("Failed checking table existence for '%s': %s", table_name, exc)
        return False


def _table_columns(conn: duckdb.DuckDBPyConnection, table_name: str) -> set[str]:
    if not _table_exists(conn, table_name):
        return set()
    rows = conn.execute(f"PRAGMA table_info('{table_name}')").fetchall()
    return {str(r[1]).lower() for r in rows}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_dataframe_sha256(frame: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 digest of a DataFrame's values."""
    if frame is None or frame.empty:
        return hashlib.sha256(b"empty").hexdigest()
    csv_bytes = frame.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(csv_bytes).hexdigest()


def get_tx_seq(conn: duckdb.DuckDBPyConnection) -> int:
    """Return the current monotonic dataset transaction sequence integer."""
    if not _table_exists(conn, "dataset_meta"):
        return 0
    rows = conn.execute("SELECT value FROM dataset_meta WHERE key = 'tx_seq'").fetchall()
    row = rows[0] if rows else None
    if row is None or row[0] is None:
        return 0
    try:
        return int(row[0])
    except (TypeError, ValueError):
        return 0


def _bump_tx_seq(conn: duckdb.DuckDBPyConnection) -> int:
    """Increment and persist ``tx_seq`` in ``dataset_meta``."""
    nxt = get_tx_seq(conn) + 1
    if _table_exists(conn, "dataset_meta"):
        conn.execute(
            "INSERT OR REPLACE INTO dataset_meta (key, value) VALUES ('tx_seq', ?)",
            [str(nxt)],
        )
    return nxt


def _order_records_df(df: pd.DataFrame) -> pd.DataFrame:
    """Return records sorted deterministically by channel, event timestamp, and period."""
    if df is None or df.empty:
        return df
    work = df.copy()
    work["_ch"] = work["channel_id"].astype(str) if "channel_id" in work.columns else "default"
    work["_p_key"] = [sort_key_for_period(p) for p in work["period"].tolist()]
    if "event_time_utc" in work.columns and work["event_time_utc"].notna().all():
        work = work.sort_values(["_ch", "event_time_utc", "_p_key"], kind="stable")
    else:
        work = work.sort_values(["_ch", "_p_key"], kind="stable")
    return work.drop(columns=["_ch", "_p_key"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Write operations
# ---------------------------------------------------------------------------

def save_import_batch(
    conn: duckdb.DuckDBPyConnection,
    import_id: str,
    filename: str,
    rows_total: int,
    rows_valid: int,
    rows_excluded: int,
    source_type: str,
    channel_id: str = "default",
    payload_sha256: Optional[str] = None,
) -> None:
    """Insert or ignore a batch provenance record in ``import_batches``."""
    conn.execute(
        """
        INSERT OR IGNORE INTO import_batches
            (import_id, channel_id, filename, rows_total, rows_valid, rows_excluded, source_type, payload_sha256)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            import_id,
            channel_id or "default",
            filename,
            int(rows_total),
            int(rows_valid),
            int(rows_excluded),
            source_type,
            payload_sha256,
        ],
    )


def save_raw_rows(
    conn: duckdb.DuckDBPyConnection,
    import_id: str,
    filename: str,
    raw_df: pd.DataFrame,
    channel_id: str = "default",
) -> None:
    """Bulk-insert unique rows of *raw_df* for *import_id* into ``raw_imports``."""
    if raw_df is None or raw_df.empty or not _table_exists(conn, "raw_imports"):
        return

    existing_rows = conn.execute(
        "SELECT COUNT(*) FROM raw_imports WHERE import_id = ?",
        [import_id],
    ).fetchall()
    existing_cnt = existing_rows[0] if existing_rows else None
    if existing_cnt and int(existing_cnt[0]) > 0:
        return

    rows = []
    for idx, row in raw_df.iterrows():
        raw_json = json.dumps(
            {k: (v if pd.notna(v) else None) for k, v in row.items()},
            default=str,
        )
        ch_val = str(row.get("channel_id") or channel_id or "default").strip() or "default"
        p_val = str(row.get("period", row.get("Period", ""))) if any(c in row.index for c in ("period", "Period")) else None
        n_val = str(row.get("number", row.get("Number", ""))) if any(c in row.index for c in ("number", "Number")) else None
        bs_val = str(row.get("big_small", row.get("Big/Small", row.get("BigSmall", "")))) if any(c in row.index for c in ("big_small", "Big/Small", "BigSmall")) else None
        c_val = str(row.get("colors", row.get("Colors", row.get("Colour", "")))) if any(c in row.index for c in ("colors", "Colors", "Colour")) else None
        rows.append((
            import_id,
            ch_val,
            filename,
            int(idx) if isinstance(idx, (int, float)) else 0,
            p_val,
            n_val,
            bs_val,
            c_val,
            raw_json,
        ))

    stage_raw = pd.DataFrame(
        rows,
        columns=["import_id", "channel_id", "filename", "row_index", "period", "number", "big_small", "colors", "raw_json"],
    )
    conn.register("_stage_raw_rows", stage_raw)
    try:
        conn.execute(
            """
            INSERT INTO raw_imports
                (import_id, channel_id, filename, row_index, period, number, big_small, colors, raw_json)
            SELECT import_id, channel_id, filename, row_index, period, number, big_small, colors, raw_json
            FROM _stage_raw_rows
            """
        )
    finally:
        conn.unregister("_stage_raw_rows")


def _normalize_ts_value(val: Any) -> Optional[pd.Timestamp]:
    if val is None or pd.isna(val):
        return None
    ts = pd.Timestamp(val)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


def _ts_equal(ts_a: Any, ts_b: Any) -> bool:
    norm_a = _normalize_ts_value(ts_a)
    norm_b = _normalize_ts_value(ts_b)
    if norm_a is None and norm_b is None:
        return True
    if norm_a is None or norm_b is None:
        return False
    return norm_a == norm_b


def save_records(
    conn: duckdb.DuckDBPyConnection,
    import_id: str,
    clean_df: pd.DataFrame,
    channel_id: Optional[str] = None,
) -> dict[str, int]:
    """Insert validated records by ``(channel_id, period)`` and audit duplicates/conflicts.

    Conflicting duplicate values — both across imports and within the same batch
    (including ``event_time_utc`` diffs) — are logged explicitly into
    ``record_revisions`` rather than silently dropped.
    """
    summary = {"inserted": 0, "exact_duplicates": 0, "conflicting_duplicates": 0}
    if clean_df is None or clean_df.empty or not _table_exists(conn, "records"):
        return summary

    if "channel_id" in clean_df.columns:
        ch_series = clean_df["channel_id"].fillna(channel_id or "default").astype(str).str.strip()
        ch_series = ch_series.where(ch_series != "", channel_id or "default")
    else:
        p_str = clean_df["period"].astype(str)
        default_ch = channel_id or "default"
        ch_series = pd.Series(default_ch, index=clean_df.index, dtype="object")
        if channel_id is None:
            ch_series = ch_series.where(~p_str.str.startswith("SYNTH"), "synthetic_rng")
            ch_series = ch_series.where(~p_str.str.startswith("SIM-"), "simulation_fallback")

    ts_col = "timestamp" if "timestamp" in clean_df.columns else ("event_time_utc" if "event_time_utc" in clean_df.columns else None)
    if ts_col is not None:
        evt_series = pd.to_datetime(clean_df[ts_col], errors="coerce", utc=True, format="mixed").dt.tz_convert(None)
    else:
        evt_series = pd.Series(pd.NaT, index=clean_df.index, dtype="datetime64[ns]")

    raw_stage = pd.DataFrame({
        "channel_id": ch_series.astype(str),
        "period": clean_df["period"].astype(str).str.strip(),
        "event_time_utc": evt_series,
        "number": clean_df["number"].astype(int),
        "big_small": (
            clean_df["big_small"].where(clean_df["big_small"].notna(), None).astype(object)
            if "big_small" in clean_df.columns
            else None
        ),
        "colors": (
            clean_df["colors"].where(clean_df["colors"].notna(), None).astype(object)
            if "colors" in clean_df.columns
            else None
        ),
        "import_id": str(import_id),
    })

    rev_rows: list[tuple[Any, ...]] = []
    dup_mask = raw_stage.duplicated(subset=["channel_id", "period"], keep="first")
    if dup_mask.any():
        canonical_map: dict[tuple[str, str], tuple[int, Optional[str], Optional[str], Optional[pd.Timestamp]]] = {}
        keep_rows = raw_stage.loc[~dup_mask]
        for row in keep_rows.itertuples(index=False):
            canonical_map[(str(row.channel_id), str(row.period))] = (
                int(row.number),
                None if pd.isna(row.big_small) else str(row.big_small),
                None if pd.isna(row.colors) else str(row.colors),
                _normalize_ts_value(row.event_time_utc),
            )
        for row in raw_stage.loc[dup_mask].itertuples(index=False):
            key = (str(row.channel_id), str(row.period))
            ex_num, ex_bs, ex_col, ex_evt = canonical_map[key]
            in_num = int(row.number)
            in_bs = None if pd.isna(row.big_small) else str(row.big_small)
            in_col = None if pd.isna(row.colors) else str(row.colors)
            in_evt = _normalize_ts_value(row.event_time_utc)
            differs = (
                ex_num != in_num
                or (ex_bs or "") != (in_bs or "")
                or (ex_col or "") != (in_col or "")
                or not _ts_equal(ex_evt, in_evt)
            )
            ctype = "intra_batch_value_conflict" if differs else "intra_batch_exact_duplicate"
            if differs:
                summary["conflicting_duplicates"] += 1
            else:
                summary["exact_duplicates"] += 1
            rev_rows.append((
                f"{import_id}_{uuid.uuid4().hex[:12]}",
                key[0],
                key[1],
                ex_num,
                in_num,
                ex_bs,
                in_bs,
                ex_col,
                in_col,
                ex_evt,
                in_evt,
                str(import_id),
                str(import_id),
                ctype,
            ))

    stage_df = raw_stage.loc[~dup_mask].reset_index(drop=True)

    conn.register("_stage_clean_records", stage_df)
    try:
        # Detect duplicates and value/timestamp conflicts against stored rows before inserting
        conflicts = conn.execute(
            """
            SELECT
                s.channel_id, s.period,
                r.number AS existing_number, s.number AS incoming_number,
                r.big_small AS existing_big_small, s.big_small AS incoming_big_small,
                r.colors AS existing_colors, s.colors AS incoming_colors,
                r.event_time_utc AS existing_event_time_utc, s.event_time_utc AS incoming_event_time_utc,
                r.import_id AS existing_import_id, s.import_id AS incoming_import_id
            FROM _stage_clean_records s
            INNER JOIN records r
                ON s.channel_id = r.channel_id AND s.period = r.period
            """
        ).fetchall()

        for row in conflicts:
            (
                ch, per, ex_num, in_num, ex_bs, in_bs, ex_col, in_col,
                ex_evt, in_evt, ex_imp, in_imp,
            ) = row
            norm_ex_evt = _normalize_ts_value(ex_evt)
            norm_in_evt = _normalize_ts_value(in_evt)
            differs = (
                int(ex_num) != int(in_num)
                or (ex_bs or "") != (in_bs or "")
                or (ex_col or "") != (in_col or "")
                or not _ts_equal(norm_ex_evt, norm_in_evt)
            )
            ctype = "value_conflict" if differs else "exact_duplicate"
            if differs:
                summary["conflicting_duplicates"] += 1
            else:
                summary["exact_duplicates"] += 1
            rev_rows.append((
                f"{import_id}_{uuid.uuid4().hex[:12]}",
                ch,
                per,
                int(ex_num),
                int(in_num),
                ex_bs,
                in_bs,
                ex_col,
                in_col,
                norm_ex_evt,
                norm_in_evt,
                ex_imp,
                in_imp,
                ctype,
            ))

        new_cnt_rows = conn.execute(
            """
            SELECT COUNT(*)
            FROM _stage_clean_records s
            LEFT JOIN records r ON s.channel_id = r.channel_id AND s.period = r.period
            WHERE r.period IS NULL
            """
        ).fetchall()
        new_cnt_row = new_cnt_rows[0] if new_cnt_rows else None
        summary["inserted"] = int(new_cnt_row[0]) if new_cnt_row else 0

        if summary["inserted"] > 0 or summary["conflicting_duplicates"] > 0 or rev_rows:
            started_tx = False
            try:
                conn.execute("BEGIN TRANSACTION")
                started_tx = True
            except duckdb.Error:
                started_tx = False
            try:
                if rev_rows and _table_exists(conn, "record_revisions"):
                    rev_table_cols = _table_columns(conn, "record_revisions")
                    has_evt_cols = (
                        "existing_event_time_utc" in rev_table_cols
                        and "incoming_event_time_utc" in rev_table_cols
                    )
                    rev_cols = [
                        "revision_id", "channel_id", "period",
                        "existing_number", "incoming_number",
                        "existing_big_small", "incoming_big_small",
                        "existing_colors", "incoming_colors",
                        "existing_event_time_utc", "incoming_event_time_utc",
                        "existing_import_id", "incoming_import_id",
                        "conflict_type",
                    ]
                    rev_df = pd.DataFrame(rev_rows, columns=rev_cols)
                    if not has_evt_cols:
                        rev_df = rev_df.drop(columns=["existing_event_time_utc", "incoming_event_time_utc"])
                        rev_cols = [c for c in rev_cols if c not in {"existing_event_time_utc", "incoming_event_time_utc"}]
                    cols_sql = ", ".join(rev_cols)
                    conn.register("_stage_revisions", rev_df)
                    try:
                        conn.execute(
                            f"""
                            INSERT INTO record_revisions ({cols_sql})
                            SELECT {cols_sql}
                            FROM _stage_revisions
                            """
                        )
                    finally:
                        conn.unregister("_stage_revisions")

                if summary["inserted"] > 0:
                    conn.execute(
                        """
                        INSERT INTO records
                            (channel_id, period, event_time_utc, number, big_small, colors, import_id)
                        SELECT s.channel_id, s.period, s.event_time_utc, s.number, s.big_small, s.colors, s.import_id
                        FROM _stage_clean_records s
                        LEFT JOIN records r ON s.channel_id = r.channel_id AND s.period = r.period
                        WHERE r.period IS NULL
                        """
                    )
                if summary["inserted"] > 0 or summary["conflicting_duplicates"] > 0:
                    _bump_tx_seq(conn)
                if started_tx:
                    conn.execute("COMMIT")
            except Exception:
                if started_tx:
                    try:
                        conn.execute("ROLLBACK")
                    except duckdb.Error:
                        pass
                raise
    finally:
        conn.unregister("_stage_clean_records")

    return summary


# ---------------------------------------------------------------------------
# Read operations
# ---------------------------------------------------------------------------

_EMPTY_RECORDS_COLS = [
    "channel_id", "period", "event_time_utc", "number",
    "big_small", "colors", "import_id", "imported_at",
]


def list_channels(conn: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    """Return all distinct channels stored in ``records`` with counts and period span."""
    if not _table_exists(conn, "records"):
        return []
    rows = conn.execute(
        """
        SELECT channel_id, COUNT(*) AS cnt, MIN(period) AS min_p, MAX(period) AS max_p
        FROM records
        GROUP BY channel_id
        ORDER BY cnt DESC, channel_id ASC
        """
    ).fetchall()
    return [
        {"channel_id": str(r[0]), "row_count": int(r[1]), "min_period": str(r[2]), "max_period": str(r[3])}
        for r in rows
    ]


def load_all_records(
    conn: duckdb.DuckDBPyConnection,
    channel_id: Optional[str] = None,
) -> pd.DataFrame:
    """Return validated records ordered cleanly, optionally filtered to one *channel_id*."""
    if not _table_exists(conn, "records"):
        return pd.DataFrame(columns=_EMPTY_RECORDS_COLS)

    if channel_id is not None:
        df = conn.execute(
            "SELECT * FROM records WHERE channel_id = ?",
            [str(channel_id)],
        ).fetchdf()
    else:
        has_live_rows = conn.execute("SELECT 1 FROM records WHERE channel_id = 'wingo_30s' LIMIT 1").fetchall()
        has_live = has_live_rows[0] if has_live_rows else None
        if has_live:
            df = conn.execute(
                """
                SELECT * FROM records
                WHERE channel_id = 'wingo_30s'
                   OR (channel_id NOT IN ('synthetic_rng', 'simulation_fallback')
                       AND period NOT LIKE 'SYNTH%'
                       AND period NOT LIKE 'SIM-%')
                """
            ).fetchdf()
        else:
            df = conn.execute("SELECT * FROM records").fetchdf()
    return _order_records_df(df)


def load_records_by_source(
    conn: duckdb.DuckDBPyConnection,
    source_filter: str = "all",
    channel_id: Optional[str] = None,
) -> pd.DataFrame:
    """Return records filtered strictly by ``channel_id`` or legacy source filter."""
    if not _table_exists(conn, "records"):
        return pd.DataFrame(columns=_EMPTY_RECORDS_COLS)


    if channel_id is not None:
        return load_all_records(conn, channel_id=channel_id)

    sf = (source_filter or "all").strip().lower()
    if sf in {"wingo_30s", "yaarwin"}:
        df = conn.execute(
            """
            SELECT * FROM records
            WHERE channel_id = 'wingo_30s'
               OR (
                   channel_id NOT IN ('synthetic_rng', 'simulation_fallback')
                   AND period NOT LIKE 'SYNTH%'
                   AND period NOT LIKE 'SIM-%'
                   AND import_id IN (SELECT import_id FROM import_batches WHERE source_type LIKE 'yaarwin%')
               )
            """
        ).fetchdf()
    elif sf in {"synthetic", "synthetic_rng"}:
        df = conn.execute(
            """
            SELECT * FROM records
            WHERE channel_id = 'synthetic_rng' OR period LIKE 'SYNTH%'
            """
        ).fetchdf()
    elif sf in {"upload", "uploaded_csv"}:
        df = conn.execute(
            """
            SELECT * FROM records
            WHERE channel_id = 'uploaded_csv'
               OR import_id IN (SELECT import_id FROM import_batches WHERE source_type IN ('csv', 'excel', 'parquet'))
            """
        ).fetchdf()
    elif sf in {"simulation_fallback"}:
        df = conn.execute(
            "SELECT * FROM records WHERE channel_id = 'simulation_fallback'"
        ).fetchdf()
    elif sf != "all":
        df = conn.execute(
            "SELECT * FROM records WHERE channel_id = ?",
            [source_filter],
        ).fetchdf()
    else:
        has_live_rows = conn.execute("SELECT 1 FROM records WHERE channel_id = 'wingo_30s' LIMIT 1").fetchall()
        has_live = has_live_rows[0] if has_live_rows else None
        if has_live:
            df = conn.execute(
                """
                SELECT * FROM records
                WHERE channel_id = 'wingo_30s'
                   OR (channel_id NOT IN ('synthetic_rng', 'simulation_fallback')
                       AND period NOT LIKE 'SYNTH%'
                       AND period NOT LIKE 'SIM-%')
                """
            ).fetchdf()
        else:
            df = conn.execute("SELECT * FROM records").fetchdf()
    return _order_records_df(df)


def load_records_by_import_batch(
    conn: duckdb.DuckDBPyConnection,
    import_id: str,
) -> pd.DataFrame:
    """Return validated records belonging to a specific *import_id* via SQL pushdown."""
    if not _table_exists(conn, "records"):
        return pd.DataFrame(columns=_EMPTY_RECORDS_COLS)

    df = conn.execute(
        "SELECT * FROM records WHERE import_id = ?",
        [str(import_id)],
    ).fetchdf()
    return _order_records_df(df)


def get_import_history(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Return all import batch metadata, most recent first."""
    if not _table_exists(conn, "import_batches"):
        return pd.DataFrame(columns=[
            "import_id", "channel_id", "filename", "imported_at",
            "rows_total", "rows_valid", "rows_excluded", "source_type", "payload_sha256",
        ])
    return conn.execute(
        "SELECT * FROM import_batches ORDER BY imported_at DESC"
    ).fetchdf()


def load_revisions(conn: duckdb.DuckDBPyConnection, limit: int = 200) -> pd.DataFrame:
    """Return recorded duplicate/conflict revision entries, newest first."""
    cols = [
        "revision_id", "channel_id", "period", "existing_number", "incoming_number",
        "existing_big_small", "incoming_big_small",
        "existing_colors", "incoming_colors", "existing_event_time_utc", "incoming_event_time_utc",
        "existing_import_id", "incoming_import_id", "conflict_type", "detected_at",
    ]
    if not _table_exists(conn, "record_revisions"):
        return pd.DataFrame(columns=cols)
    present_cols = _table_columns(conn, "record_revisions")
    select_cols = [c for c in cols if c in present_cols]
    if not select_cols:
        return pd.DataFrame(columns=cols)
    df = conn.execute(
        f"SELECT {', '.join(select_cols)} FROM record_revisions ORDER BY detected_at DESC LIMIT ?",
        [max(1, int(limit))],
    ).fetchdf()
    for c in cols:
        if c not in df.columns:
            df[c] = None
    return df[cols]


def get_record_count(conn: duckdb.DuckDBPyConnection, channel_id: Optional[str] = None) -> int:
    """Return total rows in ``records``, optionally scoped to *channel_id*."""
    if not _table_exists(conn, "records"):
        return 0
    if channel_id is not None:
        rows = conn.execute("SELECT COUNT(*) FROM records WHERE channel_id = ?", [channel_id]).fetchall()
        row = rows[0] if rows else None
    else:
        rows = conn.execute("SELECT COUNT(*) FROM records").fetchall()
        row = rows[0] if rows else None
    return int(row[0]) if row else 0


# ---------------------------------------------------------------------------
# Delete operations
# ---------------------------------------------------------------------------

def delete_import(conn: duckdb.DuckDBPyConnection, import_id: str) -> None:
    """Remove all rows associated with *import_id* across core tables and bump ``tx_seq``."""
    started_tx = False
    try:
        conn.execute("BEGIN TRANSACTION")
        started_tx = True
    except duckdb.Error:
        started_tx = False
    try:
        for table in ("raw_imports", "records", "import_batches"):
            if _table_exists(conn, table):
                conn.execute(f"DELETE FROM {table} WHERE import_id = ?", [import_id])  # noqa: S608
        if _table_exists(conn, "record_revisions"):
            conn.execute(
                "DELETE FROM record_revisions WHERE incoming_import_id = ? OR existing_import_id = ?",
                [import_id, import_id],
            )
        _bump_tx_seq(conn)
        if started_tx:
            conn.execute("COMMIT")
    except Exception:
        if started_tx:
            try:
                conn.execute("ROLLBACK")
            except duckdb.Error:
                pass
        raise


# ---------------------------------------------------------------------------
# Backup, Maintenance & Gap Detection
# ---------------------------------------------------------------------------

def backup_to_parquet(
    conn: duckdb.DuckDBPyConnection,
    target_path: Optional[str | Path] = None,
) -> str:
    """Export the validated ``records`` table to a ZSTD-compressed Parquet file."""
    if target_path is None:
        backup_dir = get_db_path().parent / "backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        target_file = backup_dir / f"wingo_backup_{ts}.parquet"
    else:
        target_file = Path(target_path)
        target_file.parent.mkdir(parents=True, exist_ok=True)

    dest_str = str(target_file.resolve()).replace("\\", "/").replace("'", "''")
    conn.execute(f"COPY records TO '{dest_str}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    return str(target_file.resolve())


def vacuum_database(conn: duckdb.DuckDBPyConnection) -> None:
    """Checkpoint WAL and vacuum DuckDB file space."""
    conn.execute("CHECKPOINT")
    conn.execute("VACUUM")


def get_period_gaps(
    conn: duckdb.DuckDBPyConnection,
    source_filter: str = "wingo_30s",
    channel_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Scan stored periods per channel and return intra-day sequential missing gaps."""
    if not _table_exists(conn, "records"):
        return []
    cols = _table_columns(conn, "records")
    sel_cols = [c for c in ("channel_id", "period", "event_time_utc") if c in cols]
    if "period" not in sel_cols:
        return []
    clauses: list[str] = []
    params: list[object] = []
    if channel_id is not None and "channel_id" in cols:
        clauses.append("channel_id = ?")
        params.append(channel_id)
    elif source_filter == "wingo_30s" and "channel_id" in cols:
        clauses.append("channel_id IN ('wingo_30s', 'default')")
    elif source_filter == "synthetic" and "channel_id" in cols:
        clauses.append("channel_id = 'synthetic_rng'")
    where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    df = conn.execute(f"SELECT {', '.join(sel_cols)} FROM records{where}", params).fetchdf()  # noqa: S608
    if df.empty or "period" not in df.columns:
        return []

    gaps: list[dict[str, Any]] = []
    channels = df["channel_id"].astype(str) if "channel_id" in df.columns else pd.Series("default", index=df.index)
    for ch_val, grp in df.groupby(channels, sort=False):
        ordered, _, _ = order_records_chronologically(grp)
        periods = ordered["period"].astype(str).tolist()
        counters = [extract_period_counter(p) for p in periods]
        for i in range(1, len(periods)):
            yw_delta = yaarwin_period_distance(periods[i - 1], periods[i])
            if yw_delta is not None:
                diff = yw_delta - 1
            elif parse_yaarwin_period(periods[i - 1]) is not None and parse_yaarwin_period(periods[i]) is not None:
                continue
            else:
                pref_prev, num_prev = counters[i - 1]
                pref_curr, num_curr = counters[i]
                if num_prev is None or num_curr is None or pref_prev != pref_curr:
                    continue
                diff = num_curr - num_prev - 1
            if 0 < diff <= 10000:
                gaps.append({
                    "channel_id": str(ch_val),
                    "prior_period": str(periods[i - 1]),
                    "next_period": str(periods[i]),
                    "missing_count": int(diff),
                })
    return gaps


# ---------------------------------------------------------------------------
# Search / filter
# ---------------------------------------------------------------------------

def search_records(
    conn: duckdb.DuckDBPyConnection,
    period_prefix: Optional[str] = None,
    number: Optional[int] = None,
    big_small: Optional[str] = None,
    channel_id: Optional[str] = None,
) -> pd.DataFrame:
    """Return records matching optional channel, period prefix, digit, and Big/Small filters."""
    if not _table_exists(conn, "records"):
        return pd.DataFrame(columns=_EMPTY_RECORDS_COLS)


    clauses: list[str] = []
    params: list[object] = []

    if channel_id is not None:
        clauses.append("channel_id = ?")
        params.append(channel_id)
    if period_prefix is not None:
        escaped_prefix = (
            str(period_prefix)
            .replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
        )
        clauses.append("period LIKE ? || '%' ESCAPE '\\'")
        params.append(escaped_prefix)
    if number is not None:
        clauses.append("number = ?")
        params.append(number)
    if big_small is not None:
        clauses.append("LOWER(big_small) = LOWER(?)")
        params.append(big_small)

    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    df = conn.execute(f"SELECT * FROM records{where}", params).fetchdf()  # noqa: S608
    return _order_records_df(df)


# ---------------------------------------------------------------------------
# Atomic Manifest-Verified Decoupled Parquet Snapshots
# ---------------------------------------------------------------------------

def _fsync_file(path: Path) -> None:
    """Flush OS file buffers to durable storage before atomic rename."""
    try:
        with path.open("r+b") as fh:
            fh.flush()
            os.fsync(fh.fileno())
    except OSError as exc:
        _logger.debug("fsync skipped or failed for '%s': %s", path, exc)


def _unlink_quietly(path: Optional[Path]) -> None:
    if path is None:
        return
    try:
        if path.exists():
            path.unlink()
    except OSError as exc:
        _logger.debug("Ignored temp cleanup error for '%s': %s", path, exc)


_SNAPSHOT_REQUIRED_COLS = ("channel_id", "period", "number", "big_small", "colors")


def stage_live_parquet_snapshot(
    conn: duckdb.DuckDBPyConnection,
    db_path: Optional[str | Path] = None,
) -> Optional[tuple[Path, Path, Path, Path, dict[str, Any], Optional[Path]]]:
    """Write a ZSTD Parquet snapshot + manifest JSON payload to UUID-unique staging paths."""
    from database.connection import _resolve_target_path, get_live_parquet_path, get_snapshot_manifest_path

    resolved_db = _resolve_target_path(db_path) if db_path is not None else None
    final_pq = get_live_parquet_path(db_path)
    final_manifest = get_snapshot_manifest_path(db_path)
    if final_pq is None or final_manifest is None or not _table_exists(conn, "records"):
        return None

    final_pq.parent.mkdir(parents=True, exist_ok=True)
    nonce = uuid.uuid4().hex[:12]
    tmp_pq = final_pq.with_name(f".{final_pq.name}.{os.getpid()}.{nonce}.tmp")
    tmp_manifest = final_manifest.with_name(f".{final_manifest.name}.{os.getpid()}.{nonce}.tmp")
    tmp_sql = str(tmp_pq.resolve()).replace("\\", "/").replace("'", "''")

    has_batches = _table_exists(conn, "import_batches")
    try:
        if has_batches:
            conn.execute(
                f"""
                COPY (
                    SELECT r.channel_id, r.period, r.event_time_utc, r.number, r.big_small,
                           r.colors, r.import_id, r.imported_at,
                           COALESCE(b.source_type, 'unknown') AS source_type
                    FROM records r
                    LEFT JOIN import_batches b ON r.import_id = b.import_id
                    ORDER BY r.channel_id, r.period
                ) TO '{tmp_sql}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )
        else:
            conn.execute(
                f"""
                COPY (
                    SELECT channel_id, period, event_time_utc, number, big_small,
                           colors, import_id, imported_at, 'unknown' AS source_type
                    FROM records
                    ORDER BY channel_id, period
                ) TO '{tmp_sql}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )
        _fsync_file(tmp_pq)

        tx_seq = get_tx_seq(conn)
        per_channel = _fetch_per_channel_watermarks(conn)
        watermark_sig = _build_watermark_signature(per_channel)
        row_cnt = int(sum(v[0] for v in per_channel.values()))
        max_p_rows = conn.execute("SELECT COALESCE(MAX(period), '') FROM records").fetchall()
        max_p_row = max_p_rows[0] if max_p_rows else None
        pq_sha = _file_sha256(tmp_pq)

        manifest_payload = {
            "schema_version": SCHEMA_VERSION,
            "tx_seq": tx_seq,
            "row_count": row_cnt,
            "max_period": str(max_p_row[0]) if max_p_row and max_p_row[0] else "",
            "watermark_sig": watermark_sig,
            "channel_counts": {ch: v[0] for ch, v in per_channel.items()},
            "channel_watermarks": {
                ch: {"count": v[0], "max_period": v[1], "digest": v[2]}
                for ch, v in per_channel.items()
            },
            "expected_columns": list(_EMPTY_RECORDS_COLS) + ["source_type"],
            "parquet_sha256": pq_sha,
            "written_utc": datetime.now(timezone.utc).isoformat(),
        }
        return tmp_pq, final_pq, tmp_manifest, final_manifest, manifest_payload, resolved_db
    except Exception:
        _unlink_quietly(tmp_pq)
        _unlink_quietly(tmp_manifest)
        raise


def _replace_with_retry(src: Path, dst: Path, max_attempts: int = 6) -> None:
    """Safely replace *dst* with *src* on Windows retrying across transient read locks."""
    for attempt in range(max_attempts):
        try:
            os.replace(src, dst)
            return
        except OSError:
            if attempt == max_attempts - 1:
                raise
            time.sleep(0.03 * (attempt + 1))


def commit_staged_parquet(
    staged: Optional[tuple[Any, ...]],
) -> Optional[str]:
    """Atomically promote ``fsync``-flushed Parquet snapshot and manifest JSON under IPC lock."""
    if staged is None:
        return None
    if len(staged) == 5:
        tmp_pq, final_pq, tmp_manifest, final_manifest, manifest_payload = staged
        resolved_db = None
    else:
        tmp_pq, final_pq, tmp_manifest, final_manifest, manifest_payload, resolved_db = staged

    lock_target = resolved_db
    if lock_target is None:
        stem = final_pq.stem[:-5] if final_pq.stem.endswith("_live") else final_pq.stem
        lock_target = final_pq.with_name(f"{stem}.duckdb")
    try:
        if not tmp_pq.exists():
            return None
        with ipc_lock(lock_target, timeout=8.0):
            if final_manifest.exists():
                try:
                    existing_manifest = json.loads(final_manifest.read_text(encoding="utf-8"))
                    if int(existing_manifest.get("tx_seq", -1)) > int(manifest_payload.get("tx_seq", -1)):
                        return str(final_pq.resolve())
                except Exception:
                    pass
            with tmp_manifest.open("w", encoding="utf-8", newline="\n") as mfh:
                mfh.write(json.dumps(manifest_payload, indent=2))
                mfh.flush()
                os.fsync(mfh.fileno())
            _fsync_file(tmp_pq)
            _replace_with_retry(tmp_pq, final_pq)
            _replace_with_retry(tmp_manifest, final_manifest)
        return str(final_pq.resolve())
    finally:
        _unlink_quietly(tmp_pq)
        _unlink_quietly(tmp_manifest)


def export_live_parquet_snapshot(
    conn: duckdb.DuckDBPyConnection,
    db_path: Optional[str | Path] = None,
) -> Optional[str]:
    """Write and atomically commit a verified, ``fsync``-flushed Parquet snapshot & manifest."""
    from database.connection import _resolve_target_path

    lock_target = _resolve_target_path(db_path) if db_path is not None else None
    with ipc_lock(lock_target, timeout=8.0):
        staged = stage_live_parquet_snapshot(conn, db_path=db_path)
        return commit_staged_parquet(staged)


def _filter_parquet_df(
    df: pd.DataFrame,
    source_filter: str,
    channel_id: Optional[str] = None,
) -> pd.DataFrame:
    """Apply strict channel/source filtering to Parquet-loaded records."""
    if df.empty:
        return df
    work = df
    ch_col = work["channel_id"].fillna("default").astype(str) if "channel_id" in work.columns else pd.Series("default", index=work.index)
    st_col = work["source_type"].fillna("").astype(str) if "source_type" in work.columns else pd.Series("", index=work.index)
    p_col = work["period"].astype(str)

    if channel_id is not None:
        work = work.loc[ch_col == str(channel_id)]
    else:
        sf = (source_filter or "all").strip().lower()
        if sf in {"wingo_30s", "yaarwin"}:
            mask = (ch_col == "wingo_30s") | (
                (~ch_col.isin(["synthetic_rng", "simulation_fallback"]))
                & st_col.str.startswith("yaarwin")
                & (~p_col.str.startswith("SYNTH"))
                & (~p_col.str.startswith("SIM-"))
            )
            work = work.loc[mask]
        elif sf in {"synthetic", "synthetic_rng"}:
            work = work.loc[(ch_col == "synthetic_rng") | p_col.str.startswith("SYNTH")]
        elif sf in {"upload", "uploaded_csv"}:
            work = work.loc[(ch_col == "uploaded_csv") | st_col.isin(["csv", "excel", "parquet"])]
        elif sf == "simulation_fallback":
            work = work.loc[ch_col == "simulation_fallback"]
        elif sf == "all":
            # If legitimate live records exist, purge synthetic/fallback records so production ledger is clean
            has_live = bool((ch_col == "wingo_30s").any())
            if has_live:
                work = work.loc[
                    (~p_col.str.startswith("SYNTH"))
                    & (~p_col.str.startswith("SIM-"))
                    & (~ch_col.isin(["synthetic_rng", "simulation_fallback"]))
                ]
        elif sf != "all":
            work = work.loc[ch_col == source_filter]

    cols = [c for c in _EMPTY_RECORDS_COLS if c in work.columns]
    return _order_records_df(work[cols])


def load_records_decoupled(
    source_filter: str = "all",
    db_path: Optional[str | Path] = None,
    *,
    channel_id: Optional[str] = None,
    timeout: float = 5.0,
) -> pd.DataFrame:
    """Strictly read-only loader preferring verified PyArrow Parquet snapshots.

    Never writes to DuckDB, mutates schema, or depends on filesystem ``st_mtime``.
    Verifies manifest ``schema_version``, ``tx_seq``, SHA-256 digest, row count, and
    required columns, then reads via PyArrow with zero DuckDB lock held. Falls back
    cleanly to a read-only DuckDB connection if the snapshot is missing, stale, or
    fails verification.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    from database.connection import (
        get_db_path,
        get_live_parquet_path,
        read_snapshot_manifest,
        scoped_connection,
    )

    resolved_db = Path(db_path).resolve() if db_path is not None else get_db_path()
    if not resolved_db.exists():
        return pd.DataFrame(columns=_EMPTY_RECORDS_COLS)


    pq_path = get_live_parquet_path(resolved_db)
    manifest = read_snapshot_manifest(resolved_db)

    # Read current DB transaction sequence cleanly via brief read-only scoped connection
    db_tx_seq = -1
    try:
        with scoped_connection(resolved_db, read_only=True, timeout=timeout) as rconn:
            if not _table_exists(rconn, "records"):
                return pd.DataFrame(columns=_EMPTY_RECORDS_COLS)

            db_tx_seq = get_tx_seq(rconn)
    except (duckdb.Error, TimeoutError, FileNotFoundError, OSError, RuntimeError) as exc:
        _logger.warning("Read-only tx_seq check failed for '%s': %s", resolved_db, exc)
        db_tx_seq = -1

    # Pure zero-write / zero-lock PyArrow read once schema, tx_seq, and SHA-256 match
    # (or when DuckDB is momentarily busy so db_tx_seq < 0, serving verified snapshot cleanly)
    manifest_tx = None
    if manifest is not None:
        try:
            manifest_tx = int(manifest.get("tx_seq", -2))
        except (TypeError, ValueError):
            manifest_tx = None
    if (
        pq_path is not None
        and pq_path.exists()
        and manifest is not None
        and manifest.get("schema_version") == SCHEMA_VERSION
        and manifest_tx is not None
        and (manifest_tx == db_tx_seq or db_tx_seq < 0)
    ):
        try:
            actual_sha = _file_sha256(pq_path)
            if actual_sha == manifest.get("parquet_sha256"):
                table = pq.read_table(pq_path, memory_map=False)
                expected_rows = manifest.get("row_count")
                if expected_rows is not None and len(table) != int(expected_rows):
                    raise ValueError(
                        f"Parquet row_count mismatch: got {len(table)}, manifest expects {expected_rows}"
                    )
                if not set(_SNAPSHOT_REQUIRED_COLS).issubset(table.column_names):
                    raise ValueError(
                        f"Parquet missing required columns: {set(_SNAPSHOT_REQUIRED_COLS) - set(table.column_names)}"
                    )
                raw_pq = table.to_pandas()
                return _filter_parquet_df(raw_pq, source_filter, channel_id=channel_id)
            _logger.warning(
                "Parquet snapshot SHA-256 mismatch for '%s'; falling back to read-only DuckDB.",
                pq_path,
            )
        except (OSError, ValueError, RuntimeError, pa.ArrowException, TypeError) as exc:
            _logger.warning(
                "Verified PyArrow Parquet read failed for '%s', falling back to read-only DuckDB: %s",
                pq_path,
                exc,
            )

    # Snapshot missing, stale, or corrupted: read purely via read-only DuckDB connection
    try:
        with scoped_connection(resolved_db, read_only=True, timeout=timeout) as rconn:
            if not _table_exists(rconn, "records"):
                return pd.DataFrame(columns=_EMPTY_RECORDS_COLS)

            if source_filter == "all" and channel_id is None:
                return load_all_records(rconn)
            return load_records_by_source(rconn, source_filter, channel_id=channel_id)
    except Exception as exc:
        _logger.warning("Read-only DuckDB fallback query notice for '%s': %s", resolved_db, exc)
        return pd.DataFrame(columns=_EMPTY_RECORDS_COLS)


class DrawRingBuffer:
    """Thread-safe in-memory ring buffer holding the most recent 500 draws for microsecond access."""
    _instance: Optional["DrawRingBuffer"] = None
    _lock = threading.RLock()

    def __init__(self, maxlen: int = 500) -> None:
        self.maxlen = maxlen
        self._buffer: deque[dict[str, Any]] = deque(maxlen=maxlen)
        self._periods: set[str] = set()
        self._df_cache: Optional[pd.DataFrame] = None
        self._last_period: str = ""

    @classmethod
    def get_instance(cls) -> "DrawRingBuffer":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def push(self, row: dict[str, Any]) -> None:
        with self._lock:
            period = str(row.get("period", "")).strip()
            if period and (period == self._last_period or period in self._periods):
                return
            if len(self._buffer) == self.maxlen and self._buffer:
                evicted_p = str(self._buffer[0].get("period", "")).strip()
                if evicted_p and evicted_p != period:
                    self._periods.discard(evicted_p)
            self._buffer.append(row)
            if period:
                self._periods.add(period)
            self._last_period = period
            self._df_cache = None

    def push_many(self, rows: Sequence[dict[str, Any]]) -> None:
        with self._lock:
            for r in rows:
                self.push(r)

    def to_dataframe(self, limit: Optional[int] = None) -> pd.DataFrame:
        with self._lock:
            if not self._buffer:
                return pd.DataFrame(columns=_EMPTY_RECORDS_COLS)
            if self._df_cache is None:
                self._df_cache = pd.DataFrame(list(self._buffer))
            df = self._df_cache
            if limit is not None and len(df) > limit:
                return df.tail(limit).copy().reset_index(drop=True)
            return df.copy().reset_index(drop=True)



# ---------------------------------------------------------------------------
# Restored Live Round Telemetry Helpers
# ---------------------------------------------------------------------------

def save_round_telemetry(
    conn: duckdb.DuckDBPyConnection,
    telemetry_rows: list[dict[str, Any]],
) -> int:
    """Idempotently persist API round telemetry metadata (premium, service_time, UTC times)."""
    if not telemetry_rows or not _table_exists(conn, "round_telemetry"):
        return 0
    rt_cols = _table_columns(conn, "round_telemetry")
    has_utc_cols = {"provider_event_time_utc", "receipt_time_utc", "source_id"}.issubset(rt_cols)

    dedup_rows: list[dict[str, Any]] = []
    seen_in_batch: set[str] = set()
    for row in telemetry_rows:
        period = str(row.get("period", "")).strip()
        if not period or period in seen_in_batch:
            continue
        seen_in_batch.add(period)
        raw_json = row.get("raw_json")
        if raw_json is not None and not isinstance(raw_json, str):
            raw_json = json.dumps(raw_json, default=str)
        rec: dict[str, Any] = {
            "period": period,
            "type_id": int(row.get("type_id", 30) or 30),
            "premium": row.get("premium"),
            "service_time": row.get("service_time"),
            "raw_json": raw_json,
        }
        if has_utc_cols:
            rec["provider_event_time_utc"] = row.get("provider_event_time_utc")
            rec["receipt_time_utc"] = row.get("receipt_time_utc")
            rec["source_id"] = str(row.get("source_id", "yaarwin_primary"))
        dedup_rows.append(rec)

    if not dedup_rows:
        return 0

    candidates = [r["period"] for r in dedup_rows]
    existing_periods: set[str] = set()
    for i in range(0, len(candidates), 400):
        chunk = candidates[i : i + 400]
        ph = ",".join("?" for _ in chunk)
        existing_periods.update(
            str(r[0])
            for r in conn.execute(f"SELECT period FROM round_telemetry WHERE period IN ({ph})", chunk).fetchall()  # noqa: S608
            if r and r[0] is not None
        )
    new_rows = [r for r in dedup_rows if r["period"] not in existing_periods]
    if not new_rows:
        return 0

    stage_df = pd.DataFrame(new_rows)
    stage_name = f"__rt_stage_{uuid.uuid4().hex[:12]}"
    conn.register(stage_name, stage_df)
    try:
        if has_utc_cols:
            conn.execute(
                f"""
                INSERT OR IGNORE INTO round_telemetry
                    (period, type_id, premium, service_time, raw_json, provider_event_time_utc, receipt_time_utc, source_id)
                SELECT period, type_id, premium, service_time, raw_json, provider_event_time_utc, receipt_time_utc, source_id
                FROM {stage_name}
                """  # noqa: S608
            )
        else:
            conn.execute(
                f"""
                INSERT OR IGNORE INTO round_telemetry
                    (period, type_id, premium, service_time, raw_json)
                SELECT period, type_id, premium, service_time, raw_json
                FROM {stage_name}
                """  # noqa: S608
            )
    finally:
        try:
            conn.unregister(stage_name)
        except duckdb.Error:
            pass
    return len(new_rows)


def load_round_telemetry(
    conn: duckdb.DuckDBPyConnection,
    limit: int = 200,
) -> pd.DataFrame:
    """Load most recent round telemetry records ordered descending by capture time / period."""
    if not _table_exists(conn, "round_telemetry"):
        return pd.DataFrame(
            columns=[
                "period",
                "type_id",
                "premium",
                "service_time",
                "raw_json",
                "captured_at",
                "provider_event_time_utc",
                "receipt_time_utc",
                "source_id",
            ]
        )
    return conn.execute(
        """
        SELECT *
        FROM round_telemetry
        ORDER BY captured_at DESC, period DESC
        LIMIT ?
        """,
        [max(1, int(limit))],
    ).fetchdf()

