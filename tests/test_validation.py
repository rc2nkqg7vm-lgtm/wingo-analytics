"""Tests for the validation module (core.validation)."""

from __future__ import annotations

import pandas as pd

from core.ingest import normalize_records
from core.validation import validate_records


class TestDuplicateHandling:
    """Duplicate period IDs should be flagged and excluded."""

    def test_duplicate_detection(self) -> None:
        """Conflicting and identical duplicate rows must be flagged and excluded."""
        raw = pd.DataFrame({
            "period": ["X1", "X1", "X2", "X2", "X3"],
            "number": [0, 1, 2, 2, 4],
            "big_small": ["Small", "Small", "Small", "Small", "Small"],
            "colors": ["red|violet", "green", "red", "red", "red"],
        })
        norm, _ = normalize_records(raw)
        clean, issues, summary = validate_records(norm)

        assert len(clean) == 3, f"Expected 3 usable rows, got {len(clean)}"
        assert summary["rows_excluded"] == 2
        dup_issues = issues[issues["issue"].str.contains("duplicate", case=False)]
        assert len(dup_issues) >= 2, "Expected both conflicting and replay duplicate issues"
        assert summary["conflicting_duplicates_count"] == 1
        assert summary["duplicate_periods_count"] == 2

    def test_hybrid_timestamps_and_midnight_rollover_contiguity(self) -> None:
        """Single missing timestamp must not drop sorting, and midnight rollover must reset contiguity without inflating missing periods."""
        raw = pd.DataFrame({
            "period": ["2026111110002880", "2026111210000001", "2026111210000002", "2026111210000004"],
            "number": [1, 6, 3, 8],
            "timestamp": ["2026-11-11T23:59:30Z", "2026-11-12T00:00:00Z", None, "2026-11-12T00:01:00Z"],
        })
        norm, _ = normalize_records(raw)
        clean, _, summary = validate_records(norm)

        assert len(clean) == 4
        assert summary["sort_method"] == "hybrid_period_timestamp"
        assert summary["missing_periods_count"] == 1  # Only period 0003 missing; midnight rollover not counted as missing
        assert summary["contiguous_segments"] >= 2


class TestMissingData:
    """Rows with missing critical fields should be excluded."""

    def test_missing_number_excluded(self) -> None:
        """A row whose number is NaN after normalization must be excluded."""
        raw = pd.DataFrame({
            "period": ["A1", "A2"],
            "number": [3, None],
            "big_small": ["Small", "Big"],
            "colors": ["green", "red"],
        })
        norm, _ = normalize_records(raw)
        clean, issues, summary = validate_records(norm)

        assert len(clean) == 1, f"Expected 1 usable row, got {len(clean)}"
        err_issues = issues[issues["severity"] == "error"]
        assert not err_issues.empty, "Missing-number row should produce an error"


class TestBigSmallMismatch:
    """Conflicting Big/Small labels should create warnings."""

    def test_big_small_mismatch_warning(self) -> None:
        """number=1 with big_small='Big' should produce a warning."""
        raw = pd.DataFrame({
            "period": ["M1"],
            "number": [1],
            "big_small": ["Big"],
            "colors": ["green"],
        })
        norm, _ = normalize_records(raw)
        _clean, issues, summary = validate_records(norm)

        assert summary["warnings"] >= 1, "Expected at least one warning"
        warn_issues = issues[issues["severity"] == "warning"]
        assert not warn_issues.empty, "No warning issued for Big/Small mismatch"


class TestQualitySummary:
    """The summary dict must have all expected keys."""

    def test_quality_summary_fields(self, sample_df: pd.DataFrame) -> None:
        """Summary dict must include the documented keys."""
        norm, _ = normalize_records(sample_df)
        _clean, _issues, summary = validate_records(norm)

        for key in ("rows_uploaded", "rows_usable", "rows_excluded", "errors", "warnings"):
            assert key in summary, f"Missing key '{key}' in quality summary"


class TestSorting:
    """Validate the sort-method selection logic."""

    def test_sort_by_timestamp_when_available(self) -> None:
        """If a valid timestamp column is present the sort method must be 'timestamp'."""
        raw = pd.DataFrame({
            "period": ["T1", "T2", "T3"],
            "number": [5, 3, 8],
            "big_small": ["Big", "Small", "Big"],
            "colors": ["green|violet", "green", "red"],
            "timestamp": pd.to_datetime(
                ["2024-01-03", "2024-01-01", "2024-01-02"], utc=True
            ),
        })
        norm, _ = normalize_records(raw)
        clean, _issues, summary = validate_records(norm)

        assert summary["sort_method"] == "timestamp", (
            f"Expected sort_method='timestamp', got '{summary['sort_method']}'"
        )


class TestCleanData:
    """Clean synthetic data should have zero issues."""

    def test_all_valid_no_issues(self, sample_df: pd.DataFrame) -> None:
        """Synthetic data should pass validation with no errors or warnings."""
        norm, _ = normalize_records(sample_df)
        _clean, issues, summary = validate_records(norm)

        assert issues.empty, f"Expected zero issues, got {len(issues)}"
        assert summary["quality_score"] == 100.0


class TestSequenceGapsAndQualityScore:
    """Verify sequence gap detection and quality score calculation."""

    def test_sequence_gap_detection(self) -> None:
        """Sequential numeric periods with a gap must produce a warning."""
        raw = pd.DataFrame({
            "period": ["20261102001", "20261102005"],  # Gap of 3 periods
            "number": [3, 7],
            "big_small": ["Small", "Big"],
            "colors": ["green", "green"],
        })
        norm, _ = normalize_records(raw)
        _clean, issues, summary = validate_records(norm)

        gap_issues = issues[issues["issue"].str.contains("Sequence gap")]
        assert len(gap_issues) == 1
        assert "3 missing period" in gap_issues.iloc[0]["issue"]
        assert summary["warnings"] >= 1

    def test_fractional_number_rejected(self) -> None:
        """Fractional numbers like 3.5 should not be silently truncated to integers."""
        raw = pd.DataFrame({
            "period": ["P1"],
            "number": ["3.5"],
            "big_small": ["Small"],
            "colors": ["green"],
        })
        norm, _ = normalize_records(raw)
        clean, issues, summary = validate_records(norm)

        assert len(clean) == 0
        assert summary["rows_excluded"] == 1
        assert any("outside 0–9" in str(iss) for iss in issues["issue"])

    def test_prefixed_sim_calendar_rollover_no_false_gap(self) -> None:
        """SIM-YYYYMMDDNNNN midnight rollover must reset contiguity without reporting +9,954 false missing rows."""
        raw = pd.DataFrame({
            "period": ["SIM-202611101915", "SIM-202611101916", "SIM-202611111871", "SIM-202611111872"],
            "number": [2, 8, 1, 6],
        })
        norm, _ = normalize_records(raw, default_channel_id="sim")
        clean, _, summary = validate_records(norm)
        assert len(clean) == 4
        assert summary["missing_periods_count"] == 0
        assert summary["contiguous_segments"] == 2
        assert list(clean["period"]) == [
            "SIM-202611101915",
            "SIM-202611101916",
            "SIM-202611111871",
            "SIM-202611111872",
        ]

    def test_hybrid_opaque_timestamps_respect_has_ts_rank_and_unified_contiguity(self) -> None:
        """Opaque IDs with partial timestamps place timestamped rows first cleanly and unify block segmentation."""
        from core.validation import split_contiguous_blocks

        raw = pd.DataFrame({
            "period": ["OPQ_LATE", "OPQ_B", "OPQ_A"],
            "number": [5, 8, 1],
            "timestamp": [None, "2026-11-12T00:02:00Z", "2026-11-12T00:01:00Z"],
        })
        norm, _ = normalize_records(raw, default_channel_id="opaque")
        clean, _, summary = validate_records(norm)
        assert summary["sort_method"] == "hybrid_period_timestamp"
        assert list(clean["period"]) == ["OPQ_A", "OPQ_B", "OPQ_LATE"]
        # Validate and split_contiguous_blocks agree cleanly on opaque ID segmentation
        blocks_with_col = split_contiguous_blocks(clean, min_len=1)
        blocks_without_col = split_contiguous_blocks(clean.drop(columns=["contig_segment_id"]), min_len=1)
        assert [len(b) for b in blocks_with_col] == [len(b) for b in blocks_without_col]
        assert summary["contiguous_segments"] == len(blocks_without_col)

