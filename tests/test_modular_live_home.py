"""Tests for Modular Linked Sub-Pages & Low-Buffering Live Home."""

from streamlit.testing.v1 import AppTest
from pathlib import Path
from dashboard.live_home import HOME_SUBPAGES


def test_home_subpages_contract():
    assert len(HOME_SUBPAGES) == 5
    assert "cockpit" in HOME_SUBPAGES
    assert "bead_road" in HOME_SUBPAGES
    assert "calibration" in HOME_SUBPAGES
    assert "gpu_radar" in HOME_SUBPAGES
    assert "strategy" in HOME_SUBPAGES


def test_app_navigates_all_home_linked_pages():
    app_file = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(app_file), default_timeout=30)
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
