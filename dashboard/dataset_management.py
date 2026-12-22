"""DuckDB dataset management, revision audit viewer, and maintenance tab."""

from __future__ import annotations

from contextlib import nullcontext
import logging
from pathlib import Path
from typing import Any, Optional

import duckdb
import pandas as pd
import streamlit as st

_logger = logging.getLogger(__name__)


def render_dataset_management(
    conn: Any = None,
    db_path: Optional[str | Path] = None,
) -> None:
    """Render DuckDB batch inventory, channel summary, revision conflicts, and delete/backup controls.

    Supports either an open *conn* (tests) or managed short-lived ``scoped_connection(db_path)``.
    """
    try:
        from database.connection import _resolve_target_path, invalidate_db_watermark, scoped_connection
        from database.repository import (
            backup_to_parquet,
            delete_import,
            export_live_parquet_snapshot,
            get_import_history,
            get_record_count,
            list_channels,
            load_records_by_import_batch,
            load_revisions,
            search_records,
            vacuum_database,
        )
        from database.schema import initialize_schema
    except ImportError as exc:
        st.error(f"Database layer unavailable: {exc}")
        return

    needs_init = True
    if conn is None:
        resolved = _resolve_target_path(db_path)
        if resolved.exists():
            try:
                with scoped_connection(db_path, read_only=True) as rconn:
                    tbl_rows = rconn.execute(
                        "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'record_revisions'"
                    ).fetchall()
                    has_tbl = tbl_rows[0] if tbl_rows else None
                    if has_tbl and int(has_tbl[0]) > 0:
                        needs_init = False
                        total = get_record_count(rconn)
                        channels = list_channels(rconn)
                        history = get_import_history(rconn)
                        revisions = load_revisions(rconn, limit=100)
            except (duckdb.Error, OSError, TimeoutError, RuntimeError) as exc:
                _logger.warning("Dataset management read-only fast path fell back: %s", exc)
                needs_init = True

    if conn is not None or needs_init:
        conn_ctx = nullcontext(conn) if conn is not None else scoped_connection(db_path)
        try:
            with conn_ctx as active_conn:
                if active_conn is None:
                    st.warning("No database connection available.")
                    return
                initialize_schema(active_conn)
                total = get_record_count(active_conn)
                channels = list_channels(active_conn)
                history = get_import_history(active_conn)
                revisions = load_revisions(active_conn, limit=100)
        except Exception as exc:
            st.error(f"Database read error: {exc}")
            return

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Stored Records", f"{total:,}")
    c2.metric("Distinct Channels", f"{len(channels):,}")
    c3.metric("Logged Revision Conflicts", f"{len(revisions):,}")

    if channels:
        st.markdown("##### Stored Channel Partitions")
        st.dataframe(pd.DataFrame(channels), width="stretch", hide_index=True)

    st.divider()
    st.markdown("##### Recorded Duplicate & Conflict Revisions Ledger")
    if isinstance(revisions, pd.DataFrame) and not revisions.empty:
        st.dataframe(revisions, width="stretch", hide_index=True)
    else:
        st.info("No conflicting duplicate imports logged yet.")

    st.divider()
    st.markdown("##### Import Batch Provenance History")
    if isinstance(history, pd.DataFrame) and not history.empty:
        st.dataframe(history.head(100), width="stretch", hide_index=True)
        id_col = "import_id" if "import_id" in history.columns else history.columns[0]
        batch_ids = history[id_col].tolist()
    else:
        st.info("No import batches found.")
        batch_ids = []

    if batch_ids:
        st.divider()
        st.markdown("##### Inspect or Delete Import Batch")
        selected = st.selectbox("Select import batch", batch_ids[:200], key="batch_select")
        if selected and st.button("Load batch records", key="load_batch"):
            with (nullcontext(conn) if conn is not None else scoped_connection(db_path, read_only=True)) as rc:
                batch_r = load_records_by_import_batch(rc, str(selected))
            st.dataframe(batch_r, width="stretch", hide_index=True)
            st.caption(f"Showing {len(batch_r):,} records from batch `{selected}`.")

        delete_target = st.selectbox("Select batch to delete", batch_ids[:200], key="delete_select")
        confirm = st.checkbox(f"Confirm permanent deletion of batch `{delete_target}`", key="delete_confirm")
        if st.button("Delete Batch", key="delete_btn", disabled=not confirm):
            try:
                with (nullcontext(conn) if conn is not None else scoped_connection(db_path)) as wc:
                    delete_import(wc, str(delete_target))
                    export_live_parquet_snapshot(wc, db_path=db_path)
                invalidate_db_watermark(db_path)
                st.success(f"Batch `{delete_target}` deleted and snapshot refreshed.")
                st.rerun()
            except Exception as exc:
                st.error(f"Error during deletion: {exc}")

    st.divider()
    st.markdown("##### Database Search & Parquet Archive")
    sc1, sc2 = st.columns([1, 2])
    with sc1:
        field = st.selectbox("Search field", ["period", "number", "big_small", "channel_id"], key="search_field")
    with sc2:
        query = st.text_input("Query value (prefix match for period)", key="search_q")

    if query and st.button("Search", key="search_btn"):
        with (nullcontext(conn) if conn is not None else scoped_connection(db_path, read_only=True)) as qc:
            if field == "period":
                results = search_records(qc, period_prefix=query)
            elif field == "number":
                try:
                    results = search_records(qc, number=int(query))
                except ValueError:
                    results = pd.DataFrame()
            elif field == "big_small":
                results = search_records(qc, big_small=query)
            else:
                results = search_records(qc, channel_id=query)
        st.dataframe(results, width="stretch", hide_index=True)
        st.caption(f"Found {len(results):,} matching record(s).")

    m1, m2 = st.columns(2)
    with m1:
        if st.button("Create ZSTD Parquet Backup", key="backup_pq_btn"):
            with (nullcontext(conn) if conn is not None else scoped_connection(db_path, read_only=True)) as bc:
                out_path = backup_to_parquet(bc)
            st.success(f"Parquet backup saved to `{out_path}`.")
    with m2:
        if st.button("Checkpoint & Vacuum DB", key="vacuum_db_btn"):
            with (nullcontext(conn) if conn is not None else scoped_connection(db_path)) as vc:
                vacuum_database(vc)
            st.success("DuckDB checkpoint and vacuum completed.")
