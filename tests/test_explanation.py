"""Unit tests for the statistical explanation and research narrative synthesis engine."""

from __future__ import annotations


from core.analysis import run_full_analysis
from core.explanation import generate_statistical_narrative
from core.ingest import make_synthetic_history, normalize_records
from core.validation import validate_records


class TestExplanationLayer:
    """Test suite for structured narrative generation."""

    def test_narrative_generation_with_synthetic_data(self) -> None:
        raw = make_synthetic_history(300, seed=42)
        norm, _ = normalize_records(raw)
        clean, _, quality = validate_records(norm)
        analysis = run_full_analysis(clean)

        narrative = generate_statistical_narrative(analysis, quality)

        assert isinstance(narrative, dict)
        assert "executive_summary" in narrative
        assert "data_integrity" in narrative
        assert "uniformity_findings" in narrative
        assert "binary_balance_findings" in narrative
        assert "independence_findings" in narrative
        assert "temporal_stability_findings" in narrative
        assert "academic_limitations" in narrative

        # Check that strings are non-empty and well-formed
        for key, val in narrative.items():
            assert isinstance(val, str)
            assert len(val) > 20

        # Check safety & academic disclaimers
        assert "retrospective statistical evaluation" in narrative["academic_limitations"]
        assert "neither forecasts future draws nor provides actionable wagering guidance" in narrative["academic_limitations"]
        assert "300" in narrative["executive_summary"]

    def test_narrative_with_empty_or_minimal_data(self) -> None:
        quality = {"rows_usable": 0, "quality_score": 0.0}
        analysis = {}

        narrative = generate_statistical_narrative(analysis, quality)
        assert isinstance(narrative, dict)
        assert "No validated records" in narrative["executive_summary"]
        assert "insufficient sample size" in narrative["uniformity_findings"].lower()
