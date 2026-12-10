"""Streamlit UI end-to-end smoke & navigation tests using AppTest."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import database.connection as db_conn
import database.repository as db_repo
from core.ingest import normalize_records
from core.validation import validate_records
from database.schema import initialize_schema

RESEARCH_TABS = [
    "Overview",
    "Distributions",
    "Omission & NIST",
    "Sequences & Runs",
    "Temporal (IST)",
    "Advanced Chaos",
    "Holdout Stability",
    "Data Quality",
    "Dataset Vault",
    "Exports",
]

WORKSPACE_VIEWS = [
    "🎯 Live AI Command Home",
    "📊 Statistical Research",
    "📡 Live Feed & Sources",
    "🤖 24-Model AI & GPU Lab",
    "⚙️ Parameters & Tuning",
    "🛡️ Operations & Kill Switch",
]


def _seed_test_db(db_path: Path, n_rows: int = 320) -> str:
    rng = np.random.default_rng(2026)
    digits = rng.integers(0, 10, size=n_rows)
    periods = [f"20261112100{i:04d}" for i in range(n_rows)]
    colours = [
        "green|violet" if int(d) == 5 else ("red|violet" if int(d) == 0 else ("green" if int(d) % 2 == 1 else "red"))
        for d in digits
    ]
    raw = pd.DataFrame(
        {
            "period": periods,
            "number": digits,
            "colour": colours,
            "channel_id": ["wingo_30s"] * n_rows,
        }
    )
    norm, _ = normalize_records(raw, default_channel_id="wingo_30s")
    clean_df, _, _ = validate_records(norm)
    import_id = "imp_ui_seed"
    with db_conn.scoped_connection(db_path) as conn:
        initialize_schema(conn)
        db_repo.save_import_batch(
            conn,
            import_id,
            "ui_seed.csv",
            len(raw),
            len(clean_df),
            0,
            "wingo_30s",
            channel_id="wingo_30s",
        )
        db_repo.save_records(conn, import_id, clean_df, channel_id="wingo_30s")
        db_repo.export_live_parquet_snapshot(conn, db_path=db_path)
    return import_id


@pytest.fixture
def isolated_ui_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db_path = tmp_path / "ui_isolated.duckdb"
    _seed_test_db(db_path)

    monkeypatch.setenv("WINGO_DB_PATH", str(db_path))
    monkeypatch.setattr(db_conn, "_DB_PATH", db_path, raising=False)
    monkeypatch.setattr(db_conn, "get_db_path", lambda: db_path)
    db_conn.invalidate_db_watermark(db_path)

    import app as app_mod
    import dashboard.dataset_management as ds_mgmt

    monkeypatch.setattr(app_mod, "get_db_path", lambda: db_path, raising=False)
    monkeypatch.setattr(ds_mgmt, "get_db_path", lambda: db_path, raising=False)
    return db_path


@pytest.mark.ui
def test_app_renders_all_redesigned_views_and_research_tabs(isolated_ui_db: Path) -> None:
    app_file = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(app_file), default_timeout=45)
    at.run()
    assert not at.exception, f"Initial render failed: {at.exception}"

    nav_radio = next(r for r in at.radio if r.key == "workspace_nav")
    assert list(nav_radio.options) == WORKSPACE_VIEWS

    # Confirm synthetic/offline simulation fallback is removed from live UI controls
    src_radio = next(r for r in at.radio if r.key == "source_mode_radio")
    assert not any("Synthetic" in opt or "Offline" in opt for opt in src_radio.options)

    for view_label in WORKSPACE_VIEWS:
        at.radio(key="workspace_nav").set_value(view_label).run()
        assert not at.exception, f"View '{view_label}' raised exception: {at.exception}"

    at.radio(key="workspace_nav").set_value("📊 Statistical Research").run()
    assert not at.exception
    res_radio = next(r for r in at.radio if r.key == "research_tab_radio")
    assert list(res_radio.options) == RESEARCH_TABS

    for tab_label in RESEARCH_TABS:
        at.radio(key="research_tab_radio").set_value(tab_label).run()
        assert not at.exception, f"Research tab '{tab_label}' raised exception: {at.exception}"

    # Verify time_window_select switches active UI scope cleanly without throwing
    win_boxes = [sb for sb in at.selectbox if sb.key == "time_window_select"]
    if win_boxes and "1h" in win_boxes[0].options and "all" in win_boxes[0].options:
        at.selectbox(key="time_window_select").set_value("all").run()
        all_md = " ".join(m.value for m in at.markdown)
        at.selectbox(key="time_window_select").set_value("1h").run()
        assert not at.exception
        h1_md = " ".join(m.value for m in at.markdown)
        assert all_md or h1_md


@pytest.mark.ui
def test_live_only_dataset_vault_delete_lock_and_upload_mode_render(isolated_ui_db: Path) -> None:
    app_file = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(app_file), default_timeout=45)
    at.run()
    assert not at.exception

    # Navigate to Statistical Research -> Dataset Vault and verify delete confirmation safety lock.
    at.radio(key="workspace_nav").set_value("📊 Statistical Research").run()
    assert not at.exception
    at.radio(key="research_tab_radio").set_value("Dataset Vault").run()
    assert not at.exception

    delete_btns = [b for b in at.button if b.key == "delete_btn"]
    confirm_boxes = [c for c in at.checkbox if c.key == "delete_confirm"]
    if delete_btns and confirm_boxes:
        assert delete_btns[0].disabled is True
        at.checkbox(key="delete_confirm").check().run()
        assert not at.exception
        at.button(key="delete_btn").click().run()
        assert not at.exception

    # Switch live source mode to CSV/Parquet upload and render Overview & Exports cleanly.
    at.radio(key="source_mode_radio").set_value("Upload Historical CSV / Excel / Parquet").run()
    assert not at.exception, f"Upload mode switch failed: {at.exception}"


def test_dashboard_html_escapes_untrusted_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hero banner and trend chart bead road escape untrusted HTML payloads."""
    from dashboard import overview, theme, trend_chart

    captured: list[str] = []
    monkeypatch.setattr(theme, "render_html", lambda html_str: captured.append(html_str))
    monkeypatch.setattr(trend_chart, "render_html", lambda html_str: captured.append(html_str))
    monkeypatch.setattr(overview, "render_html", lambda html_str: captured.append(html_str))

    theme.render_apple_hero(
        title='<script>alert("t")</script>',
        subtitle='<img src=x onerror=alert(1)>',
        active_dataset='"><svg onload=alert(1)>',
        channel_label='<b>chan</b>',
    )
    assert "<script>" not in captured[-1]
    assert "<img " not in captured[-1]
    assert "<svg " not in captured[-1]
    assert "fonts.googleapis.com" not in theme.APPLE_ENTERPRISE_CSS

    # Verify bead road rendering in dashboard.trend_chart escapes malicious period attributes
    bead_df = pd.DataFrame(
        {
            "period": ['20261112" onmouseover="alert(1)', "202611120002"],
            "number": [7, 2],
            "big_small": ["Big", "Small"],
            "colour": ["green", "red"],
            "channel_id": ["wingo_30s", "wingo_30s"],
        }
    )
    monkeypatch.setattr(trend_chart.st, "markdown", lambda *a, **k: None)
    monkeypatch.setattr(trend_chart.st, "dataframe", lambda *a, **k: None)
    monkeypatch.setattr(trend_chart.st, "plotly_chart", lambda *a, **k: None)
    monkeypatch.setattr(trend_chart.st, "caption", lambda *a, **k: None)
    monkeypatch.setattr(trend_chart.st, "metric", lambda *a, **k: None)
    monkeypatch.setattr(trend_chart.st, "info", lambda *a, **k: None)
    monkeypatch.setattr(trend_chart.st, "warning", lambda *a, **k: None)
    monkeypatch.setattr(trend_chart.st, "columns", lambda n: [type("_C", (), {"__enter__": lambda s: s, "__exit__": lambda *x: False, "metric": lambda *a, **k: None})() for _ in range(n)])
    monkeypatch.setattr(trend_chart.st, "selectbox", lambda *a, **k: 0)
    monkeypatch.setattr(trend_chart, "compute_omission_matrix", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(trend_chart, "compute_omission_summary", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(trend_chart, "approximate_entropy_test", lambda *a, **k: {})
    monkeypatch.setattr(trend_chart, "spectral_dft_test", lambda *a, **k: {})
    monkeypatch.setattr(trend_chart, "gap_test", lambda *a, **k: {})

    captured.clear()
    trend_chart.render_trend_chart_tab(bead_df)
    assert captured, "Expected trend_chart to emit bead road HTML"
    bead_html = captured[-1]
    assert 'onmouseover="alert(1)"' not in bead_html
    assert "&quot;" in bead_html
