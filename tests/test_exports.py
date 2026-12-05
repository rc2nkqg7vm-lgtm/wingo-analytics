"""Tests for the export utilities (exports.csv_export, exports.json_export, exports.report_export)."""

from __future__ import annotations

import json
import pandas as pd

from core.analysis import run_full_analysis
from core.ingest import make_synthetic_history, normalize_records
from core.validation import validate_records
from exports.csv_export import export_normalized_csv
from exports.json_export import export_diagnostics_json
from exports.narrative_report import generate_academic_html, generate_academic_markdown
from exports.report_export import generate_research_report


def test_export_normalized_csv(validated_df: pd.DataFrame) -> None:
    """CSV export returns valid utf-8 bytes containing records."""
    csv_bytes = export_normalized_csv(validated_df)
    assert isinstance(csv_bytes, bytes)
    content = csv_bytes.decode("utf-8")
    assert "period" in content
    assert "number" in content


def test_export_diagnostics_json(validated_df: pd.DataFrame) -> None:
    """JSON export returns valid json bytes with required fields."""
    _clean, _issues, quality = validate_records(normalize_records(make_synthetic_history(50))[0])
    analysis = run_full_analysis(validated_df)
    json_bytes = export_diagnostics_json("Test Source", quality, analysis)
    assert isinstance(json_bytes, bytes)
    parsed = json.loads(json_bytes.decode("utf-8"))
    assert parsed["source"] == "Test Source"
    assert "number_test" in parsed
    assert "disclaimer" in parsed


def test_generate_research_report(validated_df: pd.DataFrame) -> None:
    """Full research report export containing metadata, provenance, and disclaimers."""
    _clean, _issues, quality = validate_records(normalize_records(make_synthetic_history(50))[0])
    analysis = run_full_analysis(validated_df)
    report_bytes = generate_research_report("Synthetic Run", quality, analysis)
    assert isinstance(report_bytes, bytes)
    parsed = json.loads(report_bytes.decode("utf-8"))
    assert parsed["report_metadata"]["platform"] == "WinGo Offline Statistical Research Platform"
    assert parsed["report_metadata"]["version"] == "2.0.0"
    assert "environment" in parsed["report_metadata"]
    assert "data_quality" in parsed
    assert "statistical_tests" in parsed
    assert "multiple_testing" in parsed
    assert "distributions" in parsed
    assert len(parsed["disclaimers"]) > 0


def test_generate_academic_markdown(validated_df: pd.DataFrame) -> None:
    """Markdown paper export contains canonical sections, tables, and narrative."""
    _clean, _issues, quality = validate_records(normalize_records(make_synthetic_history(50))[0])
    analysis = run_full_analysis(validated_df)
    md_text = generate_academic_markdown("Test Source", quality, analysis)
    assert isinstance(md_text, str)
    assert "# Retrospective Statistical Audit & Randomness Evaluation Report" in md_text
    assert "## 1. Executive Summary" in md_text
    assert "## 2. Data Integrity & Sequence Contiguity Audit" in md_text
    assert "## 7. Methodological Limitations" in md_text


def test_generate_academic_html(validated_df: pd.DataFrame) -> None:
    """HTML paper export contains standard HTML5 tags and styled wrapper."""
    _clean, _issues, quality = validate_records(normalize_records(make_synthetic_history(50))[0])
    analysis = run_full_analysis(validated_df)
    html_text = generate_academic_html("Test Source", quality, analysis)
    assert isinstance(html_text, str)
    assert "<!DOCTYPE html>" in html_text
    assert "<html lang=\"en\">" in html_text
    assert "Executive Summary" in html_text


def test_csv_export_neutralizes_dde_formulas() -> None:
    """CSV exporter prefixes formula triggers (=,+,-,@,\\t,\\r) on string cells and headers."""
    malicious = pd.DataFrame(
        {
            "period": ["=CMD|'/C calc'!A0", "+1+1", "-2+3", "@SUM(1,2)", "\t=1", "202611120001"],
            "note": [" =cmd()", "safe_text", " -1+2", None, "\r=bad", "ok"],
            "score": [-1.25, 0.5, 2.0, -3.0, 1.0, 0.0],
        }
    )
    out = export_normalized_csv(malicious).decode("utf-8")
    assert "'=CMD" in out
    assert "'+1+1" in out
    assert "'-2+3" in out
    assert "'@SUM" in out
    assert "'\t=1" in out
    assert "' =cmd()" in out
    assert "' -1+2" in out
    assert "'\r=bad" in out
    assert ",-1.25" in out  # genuine float column stays numeric


def test_json_export_serializes_nat_and_nan_as_null() -> None:
    """JSON exporter turns pd.NaT, np.datetime64('NaT'), NaN, and Inf into JSON null."""
    analysis = {"number_test": {"p_value": float("nan")}, "disclaimer": "test"}
    quality = {
        "nat_scalar": pd.NaT,
        "np_nat": __import__("numpy").datetime64("NaT", "ns"),
        "inf_val": float("inf"),
        "ts_df": pd.DataFrame([{"period": "1", "event_time": pd.NaT}]),
    }
    raw = export_diagnostics_json("NaT Test", quality, analysis)
    parsed = json.loads(raw.decode("utf-8"))
    assert '"NaT"' not in raw.decode("utf-8")
    assert parsed["number_test"]["p_value"] is None


def test_markdown_falsy_zero_permutation_p_value(validated_df: pd.DataFrame) -> None:
    """Exact p_value_permutation == 0.0 must render 0.00000 rather than falling back to asymptotic p_value."""
    _clean, _issues, quality = validate_records(normalize_records(make_synthetic_history(50))[0])
    analysis = run_full_analysis(validated_df)
    analysis["transition_test"]["p_value_permutation"] = 0.0
    analysis["transition_test"]["p_value"] = 0.77777
    md_text = generate_academic_markdown("Falsy Zero Test", quality, analysis)
    assert "0.00000" in md_text
    assert "0.77777" not in md_text
