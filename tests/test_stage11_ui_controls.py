"""Stage 11 tests: Unified Streamlit Control Center Navigation, Time Windows & Panel Smoke Tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from analytics.ml_tiers import ML_SCALE_TIERS, USER_GPU_MODES
from core.ingest import make_synthetic_history, normalize_records
from core.validation import validate_records
import database.connection as db_conn
import database.repository as db_repo
from database.schema import initialize_schema


@pytest.fixture
def isolated_control_center_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db_path = tmp_path / "control_center_ui.duckdb"
    raw = make_synthetic_history(n=140, seed=99, channel_id="synthetic_rng")
    norm, _ = normalize_records(raw, default_channel_id="synthetic_rng")
    clean, _, _ = validate_records(norm)
    with db_conn.scoped_connection(db_path) as conn:
        initialize_schema(conn)
        db_repo.save_import_batch(
            conn,
            "imp_stage11_ui",
            "stage11_ui.csv",
            len(raw),
            len(clean),
            0,
            "synthetic",
            channel_id="synthetic_rng",
        )
        db_repo.save_records(conn, "imp_stage11_ui", clean, channel_id="synthetic_rng")
        db_repo.export_live_parquet_snapshot(conn, db_path=db_path)

    monkeypatch.setenv("WINGO_DB_PATH", str(db_path))
    monkeypatch.setattr(db_conn, "_DB_PATH", db_path, raising=False)
    monkeypatch.setattr(db_conn, "get_db_path", lambda: db_path)
    db_conn.invalidate_db_watermark(db_path)

    import app as app_mod

    monkeypatch.setattr(app_mod, "get_db_path", lambda: db_path, raising=False)
    return db_path


@pytest.mark.ui
def test_all_unified_platform_modes_and_time_windows(isolated_control_center_db: Path) -> None:
    app_file = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(app_file), default_timeout=45)
    at.run()
    assert not at.exception

    # Switch through every redesigned Command Center view
    for mode_label in [
        "🎯 Live AI Command Home",
        "📊 Statistical Research",
        "📡 Live Feed & Sources",
        "🤖 24-Model AI & GPU Lab",
        "⚙️ Parameters & Tuning",
        "🛡️ Operations & Kill Switch",
    ]:
        at.radio(key="workspace_nav").set_value(mode_label).run()
        assert not at.exception, f"Command view '{mode_label}' raised exception: {at.exception}"

    # Verify GPU Power Mode selector cleanly switches across all 3 modes
    gpu_sel = next(s for s in at.selectbox if s.key == "gpu_mode_select")
    expected_labels = [ML_SCALE_TIERS[k]["label"] for k in USER_GPU_MODES]
    assert list(gpu_sel.options) == expected_labels
    at.selectbox(key="gpu_mode_select").set_value(ML_SCALE_TIERS["pro"]["label"]).run()
    assert not at.exception

    # Verify IST Time Window selector filters honestly across 24h / 1h / custom / all
    for w in ("24h", "1h", "custom", "all"):
        at.selectbox(key="time_window_select").set_value(w).run()
        assert not at.exception, f"Time window '{w}' raised exception: {at.exception}"
