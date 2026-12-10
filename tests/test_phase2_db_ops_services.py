"""Phase 2 TDD regression tests for DuckDB indexes/perf, ingestion resilience, supervisor, and services."""

from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import patch

from core.ingest import make_synthetic_history, normalize_records
from core.validation import validate_records
from database.connection import scoped_connection
from database.repository import (
    load_records_decoupled,
    load_revisions,
    save_import_batch,
    save_records,
    save_round_telemetry,
    search_records,
    stage_live_parquet_snapshot,
    commit_staged_parquet,
)
from database.schema import initialize_schema


def test_schema_creates_point_lookup_indexes(tmp_path: Path) -> None:
    dbp = tmp_path / "idx.duckdb"
    with scoped_connection(dbp, read_only=False) as conn:
        initialize_schema(conn)
        rows = conn.execute("SELECT index_name FROM duckdb_indexes()").fetchall()
        idx_names = {r[0] for r in rows}

    assert {
        "idx_records_import_id",
        "idx_revisions_incoming",
        "idx_revisions_existing",
        "idx_users_rbac_token_hash",
        "idx_alert_history_dedup",
    }.issubset(idx_names)


def test_repository_decoupled_corrupt_manifest_search_escape_revisions_and_telemetry(tmp_path: Path) -> None:
    dbp = tmp_path / "repo_p2.duckdb"
    raw = make_synthetic_history(n=12, seed=11, channel_id="synthetic_rng")
    norm, _ = normalize_records(raw)
    clean, _, _ = validate_records(norm)
    with scoped_connection(dbp, read_only=False) as conn:
        initialize_schema(conn)
        save_import_batch(
            conn,
            import_id="imp_r1",
            filename="seed.csv",
            rows_total=len(raw),
            rows_valid=len(clean),
            rows_excluded=0,
            source_type="synthetic",
            channel_id="synthetic_rng",
        )
        save_records(conn, "imp_r1", clean, channel_id="synthetic_rng")

        # 1. Batched telemetry save & idempotency
        added1 = save_round_telemetry(
            conn,
            [
                {"period": str(clean["period"].iloc[0]), "type_id": 30, "premium": "123", "raw_json": {"ok": 1}},
                {"period": str(clean["period"].iloc[1]), "type_id": 30, "premium": "456", "raw_json": {"ok": 2}},
            ],
        )
        added2 = save_round_telemetry(
            conn,
            [{"period": str(clean["period"].iloc[0]), "type_id": 30, "premium": "123", "raw_json": {"ok": 1}}],
        )
        assert added1 == 2
        assert added2 == 0

        # 2. search_records escapes SQL LIKE wildcards
        assert search_records(conn, period_prefix="SYNTH%").empty

        # 3. load_revisions includes existing_big_small & incoming_big_small
        revs = load_revisions(conn)
        assert "existing_big_small" in revs.columns
        assert "incoming_big_small" in revs.columns

        staged = stage_live_parquet_snapshot(conn, db_path=dbp)
        commit_staged_parquet(staged)

    from database.connection import get_snapshot_manifest_path

    # 4. Corrupt non-numeric tx_seq in manifest must fall back to DuckDB instead of crashing
    manifest_path = get_snapshot_manifest_path(dbp)
    assert manifest_path is not None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["tx_seq"] = "corrupted_non_int"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    loaded = load_records_decoupled("all", db_path=dbp)
    assert len(loaded) == len(clean)


def test_ingestion_all_disabled_sources_and_large_queue_ack(tmp_path: Path) -> None:
    from ingestion.queue import PersistentBoundedQueue
    from ingestion.sources import MultiSourceIngestionManager, SourceDescriptor

    mgr = MultiSourceIngestionManager(
        sources=[SourceDescriptor(source_id="only_one", label="Only", source_type="http", priority=1, channel_id="c", endpoint_url="https://example.com")]
    )
    assert mgr.set_source_enabled("only_one", False) is True
    assert mgr.get_active_source() is None

    q = PersistentBoundedQueue(tmp_path / "bigq.sqlite")
    qids = []
    for i in range(1105):
        enq = q.enqueue({"i": i}, source_id="s", channel_id="c")
        if enq.accepted and enq.queue_id:
            qids.append(enq.queue_id)
    assert len(qids) == 1105
    # Chunked ack must succeed past SQLite's 999 bind parameter limit
    assert q.ack(qids) == 1105


def test_supervisor_nonblocking_backoff_and_empty_backup_dir_guard(tmp_path: Path) -> None:
    from operations.supervisor import WinGoSupervisor

    sup = WinGoSupervisor(include_ui=False, include_api=False, include_poller=False)
    # Create an empty leftover bkp_* folder without manifest.json
    broot = tmp_path / "backups"
    (broot / "bkp_empty_failed").mkdir(parents=True, exist_ok=True)
    dbp = tmp_path / "sup_db.duckdb"
    with scoped_connection(dbp, read_only=False) as conn:
        initialize_schema(conn)

    res = sup.maybe_run_scheduled_backup(db_path=dbp, backup_root=broot, interval_seconds=86400.0)
    assert res is not None and res["manifest"]["backup_id"].startswith("bkp_")

    # Verify _check_and_heal_service schedules backoff cleanly without blocking sleep
    from operations.supervisor import ServiceRuntime, ServiceSpec

    srt = ServiceRuntime(
        spec=ServiceSpec(name="dummy", command=["python", "--version"], port=None, health_url=None),
        restart_timestamps=[time.monotonic()],
        status="RUNNING",
    )
    t0 = time.perf_counter()
    with patch.object(sup, "_spawn_service", return_value=True) as mock_spawn:
        sup._check_and_heal_service("dummy", srt)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.2
    # Backoff should defer immediate spawn on first check
    assert mock_spawn.call_count == 0


def test_live_trainer_reuses_singleton_fetcher_and_paper_trader_pass_idempotent(tmp_path: Path) -> None:
    from services.fetcher import get_fetcher
    from services.live_trainer import ContinuousLiveTrainer
    from services.paper_trader import PaperTradingEngine

    dbp = tmp_path / "trainer_shared.duckdb"
    shared_fetcher = get_fetcher(db_path=dbp)
    trainer = ContinuousLiveTrainer(db_path=dbp)
    assert trainer._fetcher is shared_fetcher

    pt = PaperTradingEngine(ledger_path=tmp_path / "paper.json")
    r1 = pt.settle_round(period_id="20261210001", action="PASS", units=0.0, actual_side="Big", actual_number=7)
    r2 = pt.settle_round(period_id="20261210001", action="PASS", units=0.0, actual_side="Big", actual_number=7)
    assert r1 is r2
    assert len(pt.trades) == 1
    assert (tmp_path / "paper.json").exists()
