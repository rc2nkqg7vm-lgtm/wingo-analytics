"""Stage 4 regression tests for F-26 midnight rollover and warning-free normalization."""

from __future__ import annotations

import pandas as pd

from core.ingest import normalize_records
from core.temporal import advance_yaarwin_period, parse_yaarwin_period, yaarwin_period_distance
from core.validation import validate_records


class TestYaarwinMidnightRollover:
    """Verify exact YaarWin 17-digit period rollover across daily draw limits."""

    def test_parse_and_advance_30s_midnight_rollover(self) -> None:
        parsed = parse_yaarwin_period("20261111100052880")
        assert parsed is not None
        draw_date, series_code, seq, daily_max = parsed
        assert draw_date.isoformat() == "2026-11-11"
        assert series_code == "10005"
        assert seq == 2880
        assert daily_max == 2880

        assert advance_yaarwin_period("20261111100052880", 1) == "20261112100050001"
        assert advance_yaarwin_period("20261112100050001", -1) == "20261111100052880"
        assert advance_yaarwin_period("20261111100011440", 1) == "20261112100010001"
        assert yaarwin_period_distance("20261111100052880", "20261112100050001") == 1
        assert yaarwin_period_distance("20261111100052879", "20261112100050002") == 3

    def test_validate_records_treats_exact_midnight_rollover_as_contiguous(self) -> None:
        raw = pd.DataFrame(
            {
                "channel_id": ["wingo_30s"] * 4,
                "period": [
                    "20261111100052879",
                    "20261111100052880",
                    "20261112100050001",
                    "20261112100050002",
                ],
                "number": [1, 6, 3, 8],
            }
        )
        norm, _ = normalize_records(raw)
        clean, _, summary = validate_records(norm)
        assert len(clean) == 4
        assert summary["missing_periods_count"] == 0
        assert summary["sequence_gaps_count"] == 0
        assert summary["boundary_breaks_count"] == 0
        assert summary["contiguous_segments"] == 1

    def test_validate_records_detects_missing_draws_across_midnight(self) -> None:
        raw = pd.DataFrame(
            {
                "channel_id": ["wingo_30s"] * 2,
                "period": ["20261111100052879", "20261112100050002"],
                "number": [2, 9],
            }
        )
        norm, _ = normalize_records(raw)
        _, _, summary = validate_records(norm)
        assert summary["missing_periods_count"] == 2  # missing 2880 and 0001
        assert summary["sequence_gaps_count"] == 1
        assert summary["contiguous_segments"] == 2

    def test_no_pandas_nat_deprecation_warning(self, recwarn) -> None:
        from core.ingest import make_synthetic_history
        from evaluation.holdout import chronological_split

        ch_a = make_synthetic_history(20, seed=1, channel_id="a")
        ch_b = make_synthetic_history(20, seed=2, channel_id="b")
        norm, _ = normalize_records(pd.concat([ch_a, ch_b], ignore_index=True))
        _tr, _ho = chronological_split(norm, train_fraction=0.7)
        nat_warnings = [w for w in recwarn if "generic" in str(w.message).lower()]
        assert not nat_warnings
