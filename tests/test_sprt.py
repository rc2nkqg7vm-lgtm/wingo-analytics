"""Unit tests for Wald's Sequential Probability Ratio Test (SPRT)."""

from __future__ import annotations

import pandas as pd

from analytics.sprt import wald_sprt_test


class TestWaldSPRT:
    """Tests for SPRT sequential hypothesis monitoring."""

    def test_insufficient_data_returns_none(self) -> None:
        short_df = pd.DataFrame({"number": [1, 2]})
        assert wald_sprt_test(short_df) is None

    def test_sprt_boundaries_and_structure(self) -> None:
        # Balanced sequence
        bits = [1, 0] * 25
        df = pd.DataFrame({"number": bits, "big_small": ["Big" if b else "Small" for b in bits]})

        res = wald_sprt_test(df, metric="big_small", p0=0.50, p1=0.55, alpha=0.01, beta=0.01)
        assert res is not None
        assert res["n"] == 50
        assert res["upper_boundary"] > 0
        assert res["lower_boundary"] < 0
        assert len(res["trajectory"]) == 50
        assert "decision" in res


def test_sprt_downward_bias_rejects_h0_and_isolates_segments() -> None:
    import pandas as pd
    from analytics.sprt import wald_sprt_test
    from core.ingest import normalize_records

    raw_zero = pd.DataFrame({
        "period": [f"20261101{i:04d}" for i in range(1, 101)],
        "number": [0] * 100,
        "big_small": ["Small"] * 100,
    })
    df_zero, _ = normalize_records(raw_zero)
    res_zero = wald_sprt_test(df_zero, metric="big_small")
    assert res_zero is not None
    assert res_zero["decision"].startswith("Reject H0 (downward")
    assert "Accept H0" not in res_zero["decision"]

    b1 = raw_zero.iloc[:50].copy()
    b2 = pd.DataFrame({
        "period": [f"20261101{i:04d}" for i in range(100, 150)],
        "number": [0] * 50,
        "big_small": ["Small"] * 50,
    })
    df_split, _ = normalize_records(pd.concat([b1, b2], ignore_index=True))
    res_split = wald_sprt_test(df_split, metric="big_small")
    assert res_split is not None
    assert res_split["contiguous_segments"] == 2
    assert "Reject H0" in res_split["decision"]
