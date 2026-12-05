"""Comprehensive retrospective research report export (JSON)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from exports.json_export import _sanitize_for_json, get_runtime_provenance


def generate_research_report(
    source_label: str,
    quality: dict[str, Any],
    analysis: dict[str, Any],
    holdout_results: dict[str, Any] | None = None,
    stability_results: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> bytes:
    """Generate a reproducible offline research report as strict RFC-8259 JSON bytes."""
    report: dict[str, Any] = {
        "report_metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "platform": "WinGo Offline Statistical Research Platform",
            "version": "2.0.0",
            "source": source_label,
            "environment": get_runtime_provenance(),
            **(metadata or {}),
        },
        "data_quality": quality,
        "statistical_tests": {
            "digit_uniformity": analysis.get("number_test"),
            "big_small_balance": analysis.get("big_small_test"),
            "joint_colour_partition": analysis.get("colour_test"),
            "runs_test": analysis.get("runs_test"),
            "transition_independence": analysis.get("transition_test"),
            "temporal_homogeneity": analysis.get("temporal_test"),
            "entropy_analysis": analysis.get("entropy_analysis"),
        },
        "multiple_testing": analysis.get("multiple_testing"),
        "distributions": {
            "number_table": (
                analysis["number_table"].to_dict(orient="records")
                if isinstance(analysis.get("number_table"), pd.DataFrame)
                else analysis.get("number_table")
            ),
            "big_small_table": (
                analysis["big_small_table"].to_dict(orient="records")
                if isinstance(analysis.get("big_small_table"), pd.DataFrame)
                else analysis.get("big_small_table")
            ),
            "colour_table": (
                analysis["colour_table"].to_dict(orient="records")
                if isinstance(analysis.get("colour_table"), pd.DataFrame)
                else analysis.get("colour_table")
            ),
        },
        "disclaimers": [
            analysis.get("disclaimer", ""),
            "All results are retrospective statistical and data-quality diagnostics.",
            "No finding here predicts future outcomes or constitutes a betting recommendation.",
            "P-values measure compatibility with a null hypothesis, not the probability the null is true.",
            "Multiple testing inflates false discoveries; consult Holm-Bonferroni (FWER) and BH (FDR) columns.",
            "Colour and Big/Small are deterministic transforms of the number 0-9.",
        ],
    }

    if holdout_results is not None:
        report["holdout_evaluation"] = holdout_results
    if stability_results is not None:
        report["stability_analysis"] = stability_results

    return json.dumps(_sanitize_for_json(report), indent=2, allow_nan=False).encode("utf-8")
