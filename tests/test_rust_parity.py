"""Parity, fallback, and Hypothesis property tests for Rust PyO3 extension ``wingo_rs``."""

from __future__ import annotations

import json
import os
import time

from hypothesis import given, settings
from hypothesis import strategies as st
import pytest

from analytics.complexity import _lz76_count
from analytics.regime_hmm import WinGoRegimeHMM
from operations.notifications import validate_external_url
from core.temporal import advance_yaarwin_period, parse_yaarwin_period
from ml.hedging_engine import compute_dual_leg_hedge
from ml.markov_model import MultiParamMarkovModel


def _require_rust():
    try:
        import wingo_rs  # noqa: F401
    except ImportError:
        if os.environ.get("WINGO_REQUIRE_RUST_TESTS", "").strip() == "1":
            raise
        pytest.skip("wingo_rs PyO3 extension not built in this Python-only environment")
    from core.rust_accel import HAS_WINGO_RUST

    assert HAS_WINGO_RUST is True
    return wingo_rs


def test_wingo_rs_module_imported_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    wingo_rs = _require_rust()
    assert wingo_rs.advance_yaarwin_period_py("20261111100052880", 1) == "20261112100050001"

    # Verify fallback path still produces exact same result when Rust accelerator disabled
    import core.temporal as ct

    monkeypatch.setattr(ct, "HAS_WINGO_RUST", False, raising=False)
    assert ct.advance_yaarwin_period("20261111100052880", 1) == "20261112100050001"


@given(
    seq=st.lists(st.integers(min_value=0, max_value=9), min_size=1, max_size=80),
)
@settings(max_examples=40, deadline=None)
def test_hypothesis_lz76_and_markov_parity(seq: list[int]) -> None:
    wingo_rs = _require_rust()
    import analytics.complexity as ac

    s = "".join(str(d) for d in seq)
    orig_flag = ac.HAS_WINGO_RUST
    try:
        ac.HAS_WINGO_RUST = False
        py_c, py_traj = _lz76_count(s)
    finally:
        ac.HAS_WINGO_RUST = orig_flag
    rs_c, rs_traj = wingo_rs.lz76_count_py(s)
    assert rs_c == py_c
    assert list(rs_traj) == py_traj

    if len(seq) >= 12:
        mk = MultiParamMarkovModel(calibrate_constants=False).fit_sequence(seq, optimize_constants=False)
        py_h = mk.predict_horizon(seq, steps=3)
        rs_h = json.loads(wingo_rs.predict_markov_horizon_json(seq, 3))
        assert len(rs_h) == 3
        for p, r in zip(py_h, rs_h):
            assert abs(float(r["big_prob"]) - float(p["big_prob"])) < 1e-6
            assert int(r["predicted_digit"]) == int(p["predicted_digit"])


def test_hmm_hedge_temporal_and_url_security_parity() -> None:
    wingo_rs = _require_rust()
    digits = [1, 6, 8, 7, 9, 5, 2, 0, 4, 8, 7, 6, 5, 9, 8, 7, 3, 2, 6, 8] * 4

    hmm = WinGoRegimeHMM().fit(digits)
    py_hmm = hmm.decode_regime(digits)
    rs_hmm = json.loads(wingo_rs.decode_hmm_regime_json(digits))
    assert rs_hmm["active_regime"] == py_hmm["active_regime"]
    assert abs(rs_hmm["confidence"] - py_hmm["confidence"]) < 1e-3
    assert rs_hmm["current_streak"] == py_hmm["current_streak"]

    py_hedge = compute_dual_leg_hedge(
        {
            "predicted_size": "Big",
            "predicted_size_prob": 0.62,
            "predicted_color": "Green",
            "predicted_color_prob": 0.48,
            "top3_digits": [{"digit": 7, "prob": 0.15}, {"digit": 9, "prob": 0.12}, {"digit": 5, "prob": 0.10}],
        },
        base_stake=100.0,
    )
    rs_hedge = json.loads(
        wingo_rs.compute_dual_leg_hedge_json(
            "Big", 0.62, "Green", 0.48, [(7, 0.15), (9, 0.12), (5, 0.10)], 100.0
        )
    )
    assert abs(rs_hedge["total_hedged_outlay_inr"] - py_hedge["total_hedged_outlay_inr"]) < 1e-2
    assert abs(rs_hedge["full_strike_net_inr"] - py_hedge["scenarios"]["full_strike_net_inr"]) < 1e-2

    for url in ("https://yaarwin1.com/test", "http://127.0.0.1:8000/health", "http://169.254.169.254/latest", "ftp://bad.host"):
        assert wingo_rs.validate_external_url_py(url, True) == validate_external_url(url, allow_localhost=True)

    p_str = "20261215100050010"
    py_p = parse_yaarwin_period(p_str)
    rs_p = wingo_rs.parse_yaarwin_period_py(p_str)
    assert py_p is not None and rs_p is not None
    assert rs_p[0] == py_p[0].isoformat()
    assert rs_p[1] == py_p[1]
    assert rs_p[2] == py_p[2]
    assert advance_yaarwin_period(p_str, -10) == wingo_rs.advance_yaarwin_period_py(p_str, -10)


def test_microbenchmark_lz76_non_gating() -> None:
    wingo_rs = _require_rust()
    sample = "0123456789" * 200
    t0 = time.perf_counter()
    _ = wingo_rs.lz76_count_py(sample)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms >= 0.0
    assert os.getpid() > 0
