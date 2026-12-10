"""Tests for Modular Linked Sub-Pages & Low-Buffering Live Home."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from core.ingest import make_synthetic_history, normalize_records
from core.validation import validate_records
from dashboard.live_home import HOME_SUBPAGES
import database.connection as db_conn
import database.repository as db_repo
from database.schema import initialize_schema


def test_home_subpages_contract():
    assert len(HOME_SUBPAGES) == 5
    assert "cockpit" in HOME_SUBPAGES
    assert "bead_road" in HOME_SUBPAGES
    assert "calibration" in HOME_SUBPAGES
    assert "gpu_radar" in HOME_SUBPAGES
    assert "strategy" in HOME_SUBPAGES


@pytest.mark.ui
def test_app_navigates_all_home_linked_pages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "modular_home.duckdb"
    raw = make_synthetic_history(n=120, seed=17, channel_id="synthetic_rng")
    norm, _ = normalize_records(raw, default_channel_id="synthetic_rng")
    clean, _, _ = validate_records(norm)
    with db_conn.scoped_connection(db_path) as conn:
        initialize_schema(conn)
        db_repo.save_import_batch(conn, "imp_mod", "mod.csv", len(raw), len(clean), 0, "synthetic", channel_id="synthetic_rng")
        db_repo.save_records(conn, "imp_mod", clean, channel_id="synthetic_rng")
        db_repo.export_live_parquet_snapshot(conn, db_path=db_path)

    monkeypatch.setenv("WINGO_DB_PATH", str(db_path))
    monkeypatch.setattr(db_conn, "_DB_PATH", db_path, raising=False)
    monkeypatch.setattr(db_conn, "get_db_path", lambda: db_path)
    db_conn.invalidate_db_watermark(db_path)

    app_file = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(app_file), default_timeout=45)
    at.run()
    assert not at.exception

    # Default is Live AI Command Home
    subpage_radio = next((r for r in at.radio if r.key == "home_linked_page_nav"), None)
    assert subpage_radio is not None
    assert len(subpage_radio.options) == 5

    # Switch to each linked workspace view and verify zero exception
    for label in list(HOME_SUBPAGES.values()):
        at.radio(key="home_linked_page_nav").set_value(label).run()
        assert not at.exception, f"Subpage '{label}' failed: {at.exception}"
