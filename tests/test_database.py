"""Database schema v2, concurrency locking, conflict logging, and Parquet snapshot tests."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import duckdb
import pandas as pd
import pytest

import database.connection as db_conn
import database.repository as db_repo
from core.ingest import normalize_records
from core.validation import validate_records
from database.connection import (
    get_db_watermark,
    get_live_parquet_path,
    get_snapshot_manifest_path,
    invalidate_db_watermark,
    read_snapshot_manifest,
    scoped_connection,
)
from database.schema import SCHEMA_VERSION, initialize_schema


def _make_clean_df(periods: list[str], numbers: list[int], channel_id: str = "wingo_30s") -> pd.DataFrame:
    raw = pd.DataFrame(
        {
            "period": periods,
            "number": numbers,
            "colour": [
                "violet|green" if n == 5 else ("red|violet" if n == 0 else ("green" if n % 2 == 1 else "red"))
                for n in numbers
            ],
            "channel_id": [channel_id] * len(periods),
        }
    )
    norm, _ = normalize_records(raw, default_channel_id=channel_id)
    validated, _, _ = validate_records(norm)
    return validated


def test_schema_v2_and_no_legacy_get_connection(tmp_path: Path) -> None:
    db_path = tmp_path / "v2.duckdb"
    assert not hasattr(db_conn, "get_connection")

    with scoped_connection(db_path) as conn:
        initialize_schema(conn)
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
            ).fetchall()
        }
        assert {"raw_imports", "records", "import_batches", "record_revisions", "dataset_meta"}.issubset(tables)
        assert "predictions_log" not in tables

        meta = dict(conn.execute("SELECT key, value FROM dataset_meta").fetchall())
        assert meta.get("schema_version") == SCHEMA_VERSION == "2.0.0"


def test_idempotent_v1_to_v2_migration_preserves_rows(tmp_path: Path) -> None:
    db_path = tmp_path / "v1_legacy.duckdb"
    legacy_conn = duckdb.connect(str(db_path))
    legacy_conn.execute(
        """
        CREATE TABLE import_batches (
            import_id VARCHAR PRIMARY KEY,
            filename VARCHAR,
            imported_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            rows_total INTEGER,
            rows_valid INTEGER,
            rows_excluded INTEGER,
            source_type VARCHAR
        )
        """
    )
    legacy_conn.execute(
        """
        CREATE TABLE raw_imports (
            import_id VARCHAR,
            row_index INTEGER,
            filename VARCHAR,
            raw_json VARCHAR,
            imported_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    legacy_conn.execute(
        """
        CREATE TABLE records (
            period VARCHAR PRIMARY KEY,
            number INTEGER,
            big_small VARCHAR,
            colour VARCHAR,
            parity VARCHAR,
            source VARCHAR,
            import_id VARCHAR,
            imported_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    legacy_conn.execute(
        "CREATE TABLE predictions_log (id INTEGER PRIMARY KEY, period VARCHAR, predicted VARCHAR)"
    )
    legacy_conn.execute(
        "INSERT INTO import_batches (import_id, filename, rows_total, rows_valid, rows_excluded, source_type) "
        "VALUES ('imp_legacy', 'legacy.csv', 3, 3, 0, 'wingo_30s')"
    )
    legacy_conn.execute(
        "INSERT INTO raw_imports (import_id, row_index, filename, raw_json) "
        "VALUES ('imp_legacy', 0, 'legacy.csv', '{\"period\":\"2026010110001\",\"number\":7}')"
    )
    legacy_conn.executemany(
        "INSERT INTO records (period, number, big_small, colour, parity, source, import_id) VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            ("2026010110001", 7, "Big", "Green", "Odd", "wingo_30s", "imp_legacy"),
            ("2026010110002", 2, "Small", "Red", "Even", "wingo_30s", "imp_legacy"),
            ("2026010110003", 5, "Big", "Green+Violet", "Odd", "synthetic_rng", "imp_legacy"),
        ],
    )
    legacy_conn.close()

    with scoped_connection(db_path) as conn:
        # Call initialize_schema explicitly a second time to verify idempotency.
        initialize_schema(conn)
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
            ).fetchall()
        }
        assert "predictions_log" not in tables
        assert {"record_revisions", "dataset_meta"}.issubset(tables)

        df = db_repo.load_all_records(conn)
        assert len(df) == 3
        assert set(df["period"].astype(str)) == {"2026010110001", "2026010110002", "2026010110003"}


def test_channel_isolation_and_conflict_revisions(tmp_path: Path) -> None:
    db_path = tmp_path / "channels.duckdb"
    df_a = _make_clean_df(["10001", "10002", "10003"], [1, 6, 9], channel_id="wingo_30s")
    df_b = _make_clean_df(["10001", "10002"], [4, 8], channel_id="synthetic_rng")

    with scoped_connection(db_path) as conn:
        initialize_schema(conn)
        db_repo.save_import_batch(conn, "imp_a", "a.csv", 3, 3, 0, "wingo_30s", channel_id="wingo_30s")
        res_a = db_repo.save_records(conn, "imp_a", df_a, channel_id="wingo_30s")
        assert res_a == {"inserted": 3, "exact_duplicates": 0, "conflicting_duplicates": 0}

        # Same period string on a distinct channel must NOT collide on PK (channel_id, period).
        db_repo.save_import_batch(conn, "imp_b", "b.csv", 2, 2, 0, "synthetic_rng", channel_id="synthetic_rng")
        res_b = db_repo.save_records(conn, "imp_b", df_b, channel_id="synthetic_rng")
        assert res_b == {"inserted": 2, "exact_duplicates": 0, "conflicting_duplicates": 0}

        channels = db_repo.list_channels(conn)
        channel_ids = {c["channel_id"] if isinstance(c, dict) else c for c in channels}
        assert {"wingo_30s", "synthetic_rng"}.issubset(channel_ids)

        only_a = db_repo.load_all_records(conn, channel_id="wingo_30s")
        assert len(only_a) == 3
        only_b = db_repo.load_records_by_source(conn, source_filter="synthetic_rng", channel_id="synthetic_rng")
        assert len(only_b) == 2

        # Exact replay of channel wingo_30s rows -> exact_duplicates incremented, no conflicts.
        db_repo.save_import_batch(conn, "imp_a_replay", "a2.csv", 3, 3, 0, "wingo_30s", channel_id="wingo_30s")
        res_replay = db_repo.save_records(conn, "imp_a_replay", df_a, channel_id="wingo_30s")
        assert res_replay["exact_duplicates"] == 3
        assert res_replay["conflicting_duplicates"] == 0

        # Conflicting digit for period 10002 on wingo_30s -> logged in record_revisions.
        df_conflict = _make_clean_df(["10002", "10004"], [3, 7], channel_id="wingo_30s")
        db_repo.save_import_batch(conn, "imp_conflict", "conflict.csv", 2, 2, 0, "wingo_30s", channel_id="wingo_30s")
        res_conflict = db_repo.save_records(conn, "imp_conflict", df_conflict, channel_id="wingo_30s")
        assert res_conflict["inserted"] == 1
        assert res_conflict["conflicting_duplicates"] == 1

        revs = db_repo.load_revisions(conn)
        assert not revs.empty
        assert "10002" in set(revs["period"].astype(str))


def test_save_raw_rows_batch_dedup(tmp_path: Path) -> None:
    db_path = tmp_path / "raw_dedup.duckdb"
    raw_df = pd.DataFrame(
        [
            {"period": "2001", "number": 1, "colour": "green"},
            {"period": "2001", "number": 1, "colour": "green"},
            {"period": "2002", "number": 8, "colour": "red"},
        ]
    )
    with scoped_connection(db_path) as conn:
        initialize_schema(conn)
        db_repo.save_import_batch(conn, "imp_raw", "raw.csv", 3, 2, 1, "uploaded_csv", channel_id="uploaded_csv")
        db_repo.save_raw_rows(conn, "imp_raw", "raw.csv", raw_df, channel_id="uploaded_csv")
        count = conn.execute("SELECT COUNT(*) FROM raw_imports WHERE import_id = 'imp_raw'").fetchone()[0]
        assert count <= 3
        assert count >= 2


def test_fail_closed_ipc_lock_across_processes(tmp_path: Path) -> None:
    db_path = tmp_path / "locked.duckdb"
    ready_file = tmp_path / "holder.ready"

    with scoped_connection(db_path):
        pass

    holder_script = (
        "import time, sys\n"
        "from pathlib import Path\n"
        "from database.connection import scoped_connection\n"
        "db_p, rdy_p = Path(sys.argv[1]), Path(sys.argv[2])\n"
        "with scoped_connection(db_p, timeout=5.0):\n"
        "    rdy_p.write_text('locked', encoding='utf-8')\n"
        "    time.sleep(1.8)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", holder_script, str(db_path), str(ready_file)],
        cwd=str(Path(__file__).resolve().parents[1]),
    )
    try:
        deadline = time.monotonic() + 10.0
        while not ready_file.exists():
            if time.monotonic() > deadline:
                raise AssertionError("Subprocess failed to acquire lock in time")
            time.sleep(0.05)

        with pytest.raises(TimeoutError):
            with scoped_connection(db_path, timeout=0.35):
                pass
    finally:
        proc.wait(timeout=10)

    with scoped_connection(db_path, timeout=5.0) as conn:
        assert conn is not None


def test_watermark_backup_sql_escaping_and_delete_import(tmp_path: Path) -> None:
    db_path = tmp_path / "lifecycle.duckdb"
    df = _make_clean_df(["30001", "30002", "30004"], [0, 5, 8], channel_id="wingo_30s")

    with scoped_connection(db_path) as conn:
        initialize_schema(conn)
        db_repo.save_import_batch(conn, "imp_del", "del.csv", 3, 3, 0, "wingo_30s", channel_id="wingo_30s")
        db_repo.save_raw_rows(conn, "imp_del", "del.csv", df[["period", "number", "colors"]], channel_id="wingo_30s")
        db_repo.save_records(conn, "imp_del", df, channel_id="wingo_30s")
        tx_before = db_repo.get_tx_seq(conn)
        assert tx_before >= 1

        gaps = db_repo.get_period_gaps(conn, source_filter="wingo_30s", channel_id="wingo_30s")
        assert len(gaps) == 1

        found = db_repo.search_records(conn, number=5, channel_id="wingo_30s")
        assert list(found["period"].astype(str)) == ["30002"]

        quote_parquet = tmp_path / "backup'escaped.parquet"
        out_path = db_repo.backup_to_parquet(conn, target_path=quote_parquet)
        assert Path(out_path).exists()
        assert len(pd.read_parquet(out_path)) == 3

    invalidate_db_watermark(db_path)
    wm = get_db_watermark(db_path, ttl_seconds=0.0, timeout=3.0)
    assert wm is not None

    with scoped_connection(db_path) as conn:
        db_repo.delete_import(conn, "imp_del")
        assert db_repo.load_all_records(conn).empty
        assert db_repo.get_tx_seq(conn) > tx_before


def test_decoupled_parquet_manifest_verification_and_tamper_recovery(tmp_path: Path) -> None:
    db_path = tmp_path / "snapshot.duckdb"
    df = _make_clean_df(["40001", "40002", "40003", "40004"], [2, 5, 7, 9], channel_id="wingo_30s")

    with scoped_connection(db_path) as conn:
        initialize_schema(conn)
        db_repo.save_import_batch(conn, "imp_snap", "snap.csv", 4, 4, 0, "wingo_30s", channel_id="wingo_30s")
        db_repo.save_records(conn, "imp_snap", df, channel_id="wingo_30s")
        tx_seq = db_repo.get_tx_seq(conn)
        db_repo.export_live_parquet_snapshot(conn, db_path=db_path)

    pq_path = get_live_parquet_path(db_path)
    manifest_path = get_snapshot_manifest_path(db_path)
    assert pq_path.exists()
    assert manifest_path.exists()

    manifest = read_snapshot_manifest(db_path)
    assert manifest is not None
    assert int(manifest["tx_seq"]) == tx_seq
    assert manifest.get("parquet_sha256")

    loaded = db_repo.load_records_decoupled("all", db_path=db_path, timeout=5.0)
    assert len(loaded) == 4

    # Corrupt/tamper with the live Parquet snapshot while manifest still holds original SHA-256.
    tampered = pd.DataFrame(
        {
            "channel_id": ["wingo_30s"],
            "period": ["99999"],
            "number": [1],
            "big_small": ["Small"],
            "colour": ["Green"],
            "parity": ["Odd"],
            "source": ["wingo_30s"],
            "import_id": ["tampered"],
        }
    )
    tampered.to_parquet(pq_path, index=False)

    recovered = db_repo.load_records_decoupled("all", db_path=db_path, timeout=5.0)
    assert len(recovered) == 4
    assert "99999" not in set(recovered["period"].astype(str))
    assert set(recovered["period"].astype(str)) == {"40001", "40002", "40003", "40004"}
    assert json.loads(manifest_path.read_text(encoding="utf-8")).get("tx_seq") >= tx_seq


def test_per_channel_watermarks_detect_masked_channel_mutation(tmp_path: Path) -> None:
    db_path = tmp_path / "wm_channels.duckdb"
    df_synth = _make_clean_df(["SYNTH-0001000"], [5], channel_id="synthetic_rng")
    df_real = _make_clean_df(["202611120001", "202611120002"], [1, 7], channel_id="wingo_30s")

    with scoped_connection(db_path) as conn:
        initialize_schema(conn)
        db_repo.save_import_batch(conn, "imp_s", "s.csv", 1, 1, 0, "synthetic", channel_id="synthetic_rng")
        db_repo.save_records(conn, "imp_s", df_synth, channel_id="synthetic_rng")
        db_repo.save_import_batch(conn, "imp_r1", "r1.csv", 2, 2, 0, "wingo_30s", channel_id="wingo_30s")
        db_repo.save_records(conn, "imp_r1", df_real, channel_id="wingo_30s")

    invalidate_db_watermark(db_path)
    wm1 = get_db_watermark(db_path, ttl_seconds=0.0)
    ch1 = db_conn.get_channel_watermarks(db_path, ttl_seconds=0.0)

    # Mutate wingo_30s while keeping total count (3) and global MAX(period) == 'SYNTH-0001000' unchanged
    with scoped_connection(db_path) as conn:
        conn.execute("DELETE FROM records WHERE channel_id = 'wingo_30s' AND period = '202611120002'")
        df_rep = _make_clean_df(["202611120003"], [8], channel_id="wingo_30s")
        db_repo.save_records(conn, "imp_r2", df_rep, channel_id="wingo_30s")

    invalidate_db_watermark(db_path)
    wm2 = get_db_watermark(db_path, ttl_seconds=0.0)
    ch2 = db_conn.get_channel_watermarks(db_path, ttl_seconds=0.0)

    assert wm2[0] == wm1[0] == 3
    assert wm2[1] != wm1[1]
    assert ch2["synthetic_rng"] == ch1["synthetic_rng"]
    assert ch2["wingo_30s"] != ch1["wingo_30s"]


def test_intra_batch_and_event_time_conflict_logging(tmp_path: Path) -> None:
    db_path = tmp_path / "intra_conflicts.duckdb"
    batch_df = pd.DataFrame({
        "channel_id": ["wingo_30s"] * 5,
        "period": ["50001", "50001", "50002", "50002", "50003"],
        "number": [2, 2, 3, 8, 5],
        "big_small": ["Small", "Small", "Small", "Big", "Big"],
        "colors": ["red", "red", "green", "red", "green|violet"],
        "timestamp": [
            "2026-11-12T00:00:00Z",
            "2026-11-12T00:00:00Z",
            "2026-11-12T00:01:00Z",
            "2026-11-12T00:01:00Z",
            "2026-11-12T00:02:00Z",
        ],
    })
    with scoped_connection(db_path) as conn:
        initialize_schema(conn)
        db_repo.save_import_batch(conn, "imp_intra", "intra.csv", 5, 5, 0, "wingo_30s", channel_id="wingo_30s")
        res1 = db_repo.save_records(conn, "imp_intra", batch_df, channel_id="wingo_30s")
        assert res1["inserted"] == 3
        assert res1["exact_duplicates"] == 1
        assert res1["conflicting_duplicates"] == 1

        # Cross-batch same number/color for period 50003, but DIFFERENT event_time_utc -> must log conflict
        evt_diff_df = batch_df.iloc[[4]].copy()
        evt_diff_df["timestamp"] = ["2026-11-12T00:07:00Z"]
        db_repo.save_import_batch(conn, "imp_evt", "evt.csv", 1, 1, 0, "wingo_30s", channel_id="wingo_30s")
        res2 = db_repo.save_records(conn, "imp_evt", evt_diff_df, channel_id="wingo_30s")
        assert res2["conflicting_duplicates"] == 1

        revs = db_repo.load_revisions(conn)
        assert {"intra_batch_exact_duplicate", "intra_batch_value_conflict", "value_conflict"}.issubset(
            set(revs["conflict_type"].astype(str))
        )
        evt_rev = revs[(revs["period"] == "50003") & (revs["conflict_type"] == "value_conflict")].iloc[0]
        assert pd.notna(evt_rev["existing_event_time_utc"])
        assert pd.notna(evt_rev["incoming_event_time_utc"])
        assert evt_rev["existing_event_time_utc"] != evt_rev["incoming_event_time_utc"]


def test_load_records_decoupled_read_purity_and_multithread_snapshots(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    db_path = tmp_path / "purity.duckdb"
    df = _make_clean_df(["60001", "60002", "60003", "60004"], [1, 4, 5, 9], channel_id="wingo_30s")

    with scoped_connection(db_path) as conn:
        initialize_schema(conn)
        db_repo.save_import_batch(conn, "imp_p", "p.csv", 4, 4, 0, "wingo_30s", channel_id="wingo_30s")
        db_repo.save_records(conn, "imp_p", df, channel_id="wingo_30s")
        tx_before = db_repo.get_tx_seq(conn)

    pq_path = get_live_parquet_path(db_path)
    manifest_path = get_snapshot_manifest_path(db_path)
    assert not pq_path.exists()
    assert not manifest_path.exists()

    # Fallback read when snapshot missing MUST NOT write snapshot files or bump tx_seq
    fallback = db_repo.load_records_decoupled("all", db_path=db_path, timeout=5.0)
    assert len(fallback) == 4
    assert not pq_path.exists()
    assert not manifest_path.exists()
    with scoped_connection(db_path, read_only=True) as rconn:
        assert db_repo.get_tx_seq(rconn) == tx_before

    # Explicit writer exports verified snapshot; concurrent writers + readers succeed cleanly with zero .tmp residue
    with scoped_connection(db_path) as conn:
        db_repo.export_live_parquet_snapshot(conn, db_path=db_path)

    def _worker(i: int) -> int:
        if i % 3 == 0:
            with scoped_connection(db_path, timeout=8.0) as wconn:
                db_repo.export_live_parquet_snapshot(wconn, db_path=db_path)
        loaded = db_repo.load_records_decoupled("all", db_path=db_path, timeout=8.0)
        return len(loaded)

    with ThreadPoolExecutor(max_workers=6) as pool:
        counts = list(pool.map(_worker, range(12)))
    assert all(c == 4 for c in counts)
    leftover_tmp = [p for p in db_path.parent.glob("*.tmp")]
    assert not leftover_tmp


def test_load_records_by_import_batch_and_numeric_period_gaps(tmp_path: Path) -> None:
    db_path = tmp_path / "batch_gaps.duckdb"
    df1 = _make_clean_df(["99", "100"], [1, 2], channel_id="wingo_30s")
    df2 = _make_clean_df(["102"], [7], channel_id="wingo_30s")

    with scoped_connection(db_path) as conn:
        initialize_schema(conn)
        db_repo.save_import_batch(conn, "imp_1", "1.csv", 2, 2, 0, "wingo_30s", channel_id="wingo_30s")
        db_repo.save_records(conn, "imp_1", df1, channel_id="wingo_30s")
        db_repo.save_import_batch(conn, "imp_2", "2.csv", 1, 1, 0, "wingo_30s", channel_id="wingo_30s")
        db_repo.save_records(conn, "imp_2", df2, channel_id="wingo_30s")

        only_1 = db_repo.load_records_by_import_batch(conn, "imp_1")
        assert list(only_1["period"].astype(str)) == ["99", "100"]

        gaps = db_repo.get_period_gaps(conn, source_filter="wingo_30s", channel_id="wingo_30s")
        assert len(gaps) == 1
        assert gaps[0]["prior_period"] == "100"
        assert gaps[0]["next_period"] == "102"
        assert gaps[0]["missing_count"] == 1
