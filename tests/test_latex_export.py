"""Unit tests for the academic LaTeX paper export."""

from __future__ import annotations


from core.analysis import run_full_analysis
from core.ingest import make_synthetic_history, normalize_records
from core.validation import validate_records
from exports.latex_report import generate_academic_latex


class TestAcademicLaTeXReport:
    """Tests for standalone LaTeX manuscript serializer."""

    def test_latex_generation(self) -> None:
        raw = make_synthetic_history(500, seed=7)
        norm, _ = normalize_records(raw)
        clean, _, quality = validate_records(norm)
        analysis = run_full_analysis(clean)
        advanced = {
            "lempel_ziv": {
                "lz_complexity": 98,
                "null_mean": 96.4,
                "z_score": 0.42,
                "p_value": 0.674,
            },
            "markov_order": {
                "best_bic_order": 0,
                "models": [
                    {"order": 0, "free_parameters": 1, "log_likelihood": -346.5, "aic": 695.0, "bic": 699.2},
                    {"order": 1, "free_parameters": 2, "log_likelihood": -345.9, "aic": 695.8, "bic": 704.2},
                ],
            },
        }

        tex = generate_academic_latex("Test Dataset", quality, analysis, advanced)
        assert isinstance(tex, str)
        assert r"\documentclass" in tex
        assert r"\begin{document}" in tex
        assert r"\end{document}" in tex
        assert "500" in tex
        assert "100.0" in tex
        assert "Lempel-Ziv" in tex
        assert "Cohen's $w =" in tex
        assert "---" not in tex.split(r"\subsection{Global Hypothesis Tests", 1)[1].split(r"\bottomrule", 1)[0]
        assert "retrospective statistical properties" in tex

    def test_latex_escaping_and_zero_p_value(self) -> None:
        raw = make_synthetic_history(120, seed=11)
        norm, _ = normalize_records(raw)
        clean, _, quality = validate_records(norm)
        analysis = run_full_analysis(clean)
        analysis["transition_test"]["p_value_permutation"] = 0.0
        analysis["transition_test"]["p_value"] = 0.88888
        malicious_src = r"Ch_1 {braces} ^tilde~ & $100% \cmd"
        tex = generate_academic_latex(malicious_src, quality, analysis)
        assert r"\textbackslash{}" in tex
        assert r"\textbackslash\{\}" not in tex  # single-pass: no double-escaped backslash braces
        assert r"\{braces\}" in tex
        assert r"\textasciicircum{}tilde\textasciitilde{}" in tex
        assert "0.00000" in tex
        assert "0.88888" not in tex
