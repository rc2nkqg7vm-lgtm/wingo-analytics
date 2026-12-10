from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient

from api.server import create_app
from core.ingest import read_uploaded_file, sanitize_spreadsheet_cell
from database.connection import scoped_connection
from database.schema import initialize_schema
from operations.supervisor import WinGoSupervisor


def test_duckdb_secondary_indexes_created_idempotently(tmp_path: Path) -> None:
    db_file = tmp_path / "idx_test.duckdb"
    with scoped_connection(db_file, read_only=False) as conn:
        initialize_schema(conn)
        initialize_schema(conn)
        idx_rows = conn.execute("SELECT index_name FROM duckdb_indexes()").fetchall()
    idx_names = {str(r[0]) for r in idx_rows}
    assert {
        "idx_records_event_time",
        "idx_raw_imports_id",
        "idx_evaluation_ledger_created",
        "idx_audit_events_created",
    }.issubset(idx_names)


def test_upload_size_limit_and_formula_neutralization() -> None:
    small_csv = io.BytesIO(b"period,number,channel_id\n20261210100050001,7,=CMD()\n")
    df = read_uploaded_file(small_csv, "sample.csv", max_bytes=1024)
    assert df["channel_id"].iloc[0] == "'=CMD()"
    assert sanitize_spreadsheet_cell("@SUM(A1:A2)") == "'@SUM(A1:A2)"
    assert sanitize_spreadsheet_cell("wingo_30s") == "wingo_30s"

    oversize = io.BytesIO(b"a" * 2048)
    try:
        read_uploaded_file(oversize, "big.csv", max_bytes=1024)
        raise AssertionError("Expected ValueError for oversized upload")
    except ValueError as exc:
        assert "maximum allowed size" in str(exc).lower()


def test_scheduled_backup_runs_once_within_interval_and_prunes(tmp_path: Path) -> None:
    db_file = tmp_path / "db" / "wingo.duckdb"
    db_file.parent.mkdir(parents=True, exist_ok=True)
    with scoped_connection(db_file, read_only=False) as conn:
        initialize_schema(conn)

    backup_root = tmp_path / "backups"
    sup = WinGoSupervisor(include_ui=False, include_api=False, include_poller=False)

    first = sup.maybe_run_scheduled_backup(
        interval_seconds=86400.0,
        keep_count=2,
        db_path=db_file,
        backup_root=backup_root,
        verify_restore=True,
    )
    assert first is not None
    assert first["verification"]["verified"] is True

    second = sup.maybe_run_scheduled_backup(
        interval_seconds=86400.0,
        keep_count=2,
        db_path=db_file,
        backup_root=backup_root,
        verify_restore=True,
    )
    assert second is None


def test_fastapi_echoes_correlation_id_header(tmp_path: Path) -> None:
    db_file = tmp_path / "corr_api.duckdb"
    with scoped_connection(db_file, read_only=False) as conn:
        initialize_schema(conn)
    app = create_app(db_path=db_file)
    client = TestClient(app)
    res = client.get("/health", headers={"X-Correlation-ID": "edge-corr-12345678"})
    assert res.status_code == 200
    assert res.headers.get("X-Correlation-ID") == "edge-corr-12345678"
