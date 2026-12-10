"""Academic Markdown & HTML research paper compiler using canonical metrics."""

from __future__ import annotations

from datetime import datetime, timezone
import html
import math
import re
from typing import Any

import pandas as pd

from core.explanation import generate_statistical_narrative
from exports.json_export import get_runtime_provenance


def _fmt(val: Any, decimals: int = 4) -> str:
    if val is None:
        return "—"
    try:
        f = float(val)
        return f"{f:.{decimals}f}" if math.isfinite(f) else "—"
    except (TypeError, ValueError):
        return "—"


def generate_academic_markdown(
    source_label: str,
    quality: dict[str, Any],
    analysis: dict[str, Any],
    alpha: float = 0.05,
) -> str:
    """Compile a structured, verifiable research paper report in Markdown."""
    narrative = generate_statistical_narrative(analysis, quality, alpha=alpha)
    n_rows = int(quality.get("rows_usable", 0) or 0)
    prov = get_runtime_provenance()

    num_table = analysis.get("number_table")
    bs_test = analysis.get("big_small_test") or {}
    col_test = analysis.get("colour_test") or {}
    num_test = analysis.get("number_test") or {}
    runs = analysis.get("runs_test") or {}
    trans = analysis.get("transition_test") or {}
    temp = analysis.get("temporal_test") or {}
    mt = analysis.get("multiple_testing") or {}

    safe_label = str(source_label or "").replace("`", "'").replace("\n", " ").replace("\r", " ")
    md: list[str] = [
        "# Retrospective Statistical Audit & Randomness Evaluation Report",
        "",
        f"**Dataset:** `{safe_label}` | **Validated Sample Size (N):** `{n_rows:,}` | "
        f"**Alpha:** `{alpha}` | **Compiled UTC:** `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}`",
        f"**Provenance:** Python `{prov['python']}` · NumPy `{prov['numpy']}` · SciPy `{prov['scipy']}` · DuckDB `{prov['duckdb']}`",
        "",
        "> **Scope Notice:** Strictly retrospective statistical and data-quality diagnostics. No predictive or wagering claims are made.",
        "",
        "---",
        "",
        "## 1. Executive Summary",
        "",
        narrative["executive_summary"],
        "",
        "## 2. Data Integrity & Sequence Contiguity Audit",
        "",
        narrative["data_integrity"],
        "",
        "| Quality Metric | Observed Value |",
        "| :--- | ---: |",
        f"| Uploaded Records | {int(quality.get('rows_uploaded', n_rows) or 0):,} |",
        f"| Usable Records | {n_rows:,} |",
        f"| Excluded Records | {int(quality.get('rows_excluded', 0) or 0):,} |",
        f"| Data Quality Score | {quality.get('quality_score', 0.0)}% |",
        f"| Duplicate Period IDs | {int(quality.get('duplicate_periods_count', 0) or 0):,} |",
        f"| Value Conflicts (Revisions) | {int(quality.get('conflicting_duplicates_count', 0) or 0):,} |",
        f"| Missing Sequence IDs (Within Channel) | {int(quality.get('missing_periods_count', 0) or 0):,} |",
        f"| Contiguous Segments | {int(quality.get('contiguous_segments', 1) or 1):,} |",
        f"| Big/Small Mapping Mismatches | {int(quality.get('big_small_mismatches_count', 0) or 0):,} |",
        "",
        "## 3. Marginal Digit Uniformity & Confidence Intervals",
        "",
        narrative["uniformity_findings"],
        "",
    ]

    if isinstance(num_table, pd.DataFrame) and not num_table.empty:
        md.extend([
            "| Digit | Observed Count | Expected | Share | 95% Wilson CI | Holm Adj. p |",
            "| :---: | ---: | ---: | ---: | :---: | ---: |",
        ])
        for _, row in num_table.iterrows():
            d = int(row["number"])
            cnt = int(row["count"])
            exp = float(row["expected_count_if_uniform"])
            sh = f"{float(row['observed_share']):.2%}"
            ci = f"[{float(row['ci95_low']):.3f}, {float(row['ci95_high']):.3f}]"
            hp = _fmt(row.get("digit_p_holm"), 4)
            md.append(f"| **{d}** | {cnt:,} | {exp:.1f} | {sh} | {ci} | {hp} |")
        md.append("")

    md.extend([
        "## 4. Binary Balance, Colour Partition & Effect Sizes",
        "",
        narrative["binary_balance_findings"],
        "",
        "| Confirmatory Hypothesis | Test Statistic | Effect Size | Raw p | Cochran Adequate |",
        "| :--- | :--- | :--- | ---: | :---: |",
        f"| Digit Uniformity (df=9) | chi2 = {_fmt(num_test.get('statistic'), 3)} | w = {_fmt(num_test.get('cohens_w'), 4)} | {_fmt(num_test.get('p_value'), 5)} | {num_test.get('cochran_adequate', False)} |",
        f"| Big/Small Symmetry | Big share = {_fmt(bs_test.get('big_share'), 4)} | h = {_fmt(bs_test.get('cohens_h'), 4)} | {_fmt(bs_test.get('p_value'), 5)} | Exact |",
        f"| Joint Colour Partition (df=3) | chi2 = {_fmt(col_test.get('statistic'), 3)} | w = {_fmt(col_test.get('cohens_w'), 4)} | {_fmt(col_test.get('p_value'), 5)} | {col_test.get('cochran_adequate', False)} |",
        f"| Contiguous Runs Test | Z = {_fmt(runs.get('z_score'), 3)} | N_eff = {runs.get('effective_n', 0)} | {_fmt(runs.get('p_value'), 5)} | Normal approx |",
        f"| Contiguous Transition Independence | chi2 = {_fmt(trans.get('statistic'), 3)} | V = {_fmt(trans.get('cramers_v'), 4)} | {_fmt(trans.get('p_value_permutation') if trans.get('p_value_permutation') is not None else trans.get('p_value'), 5)} | {trans.get('cochran_adequate', False)} |",
        f"| Temporal Chunk Homogeneity | chi2 = {_fmt(temp.get('statistic'), 3)} | V = {_fmt(temp.get('cramers_v'), 4)} | {_fmt(temp.get('p_value'), 5)} | {temp.get('cochran_adequate', False)} |",
        "",
        "## 5. Research-Wide Multiple-Testing Control",
        "",
    ])

    mt_tests = mt.get("tests") or []
    if mt_tests:
        md.extend([
            "| Hypothesis | Raw p | Holm (FWER) p | BH (FDR) p | Reject FDR (0.05) |",
            "| :--- | ---: | ---: | ---: | :---: |",
        ])
        for t in mt_tests:
            md.append(
                f"| {t['hypothesis']} | {_fmt(t['p_raw'], 5)} | {_fmt(t['p_holm_fwer'], 5)} | "
                f"{_fmt(t['p_bh_fdr'], 5)} | {'Yes' if t['reject_fdr_05'] else 'No'} |"
            )
        md.append("")
    else:
        md.append("Insufficient confirmatory p-values available for multiplicity adjustment.")
        md.append("")

    md.extend([
        "## 6. Serial Independence & Temporal Stability",
        "",
        narrative["independence_findings"],
        "",
        narrative["temporal_stability_findings"],
        "",
        "## 7. Methodological Limitations",
        "",
        narrative["academic_limitations"],
        "",
    ])
    return "\n".join(md)


def _render_inline_md(text: str) -> str:
    escaped = html.escape(text)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)


def generate_academic_html(
    source_label: str,
    quality: dict[str, Any],
    analysis: dict[str, Any],
    alpha: float = 0.05,
) -> str:
    """Compile a self-contained HTML academic report from the canonical Markdown findings."""
    md_text = generate_academic_markdown(source_label, quality, analysis, alpha=alpha)
    prov = get_runtime_provenance()

    body_paragraphs = []
    for block in md_text.split("\n\n"):
        line = block.strip()
        if not line or line == "---":
            continue
        if line.startswith("# "):
            body_paragraphs.append(f"<h1>{_render_inline_md(line[2:])}</h1>")
        elif line.startswith("## "):
            body_paragraphs.append(f"<h2>{_render_inline_md(line[3:])}</h2>")
        elif line.startswith("> "):
            body_paragraphs.append(f"<blockquote>{_render_inline_md(line[2:])}</blockquote>")
        elif line.startswith("| "):
            rows = [r.strip() for r in line.splitlines() if r.strip()]
            table_html = ["<table>"]
            for i, row in enumerate(rows):
                if i == 1 and all(ch in "|-: " for ch in row):
                    continue
                cells = [c.strip() for c in row.strip("|").split("|")]
                tag = "th" if i == 0 else "td"
                table_html.append("<tr>" + "".join(f"<{tag}>{_render_inline_md(c)}</{tag}>" for c in cells) + "</tr>")
            table_html.append("</table>")
            body_paragraphs.append("\n".join(table_html))
        else:
            body_paragraphs.append(f"<p>{_render_inline_md(line)}</p>")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>WinGo Offline Statistical Research Report</title>
<style>
  body {{ font-family: Georgia, 'Times New Roman', serif; max-width: 960px; margin: 40px auto; padding: 0 24px; color: #1e293b; line-height: 1.65; }}
  h1 {{ font-size: 1.75rem; border-bottom: 2px solid #0f172a; padding-bottom: 8px; }}
  h2 {{ font-size: 1.25rem; color: #0f172a; margin-top: 28px; border-bottom: 1px solid #cbd5e1; padding-bottom: 4px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 16px 0; font-family: system-ui, sans-serif; font-size: 0.9rem; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 8px 10px; text-align: left; }}
  th {{ background: #f8fafc; font-weight: 600; }}
  blockquote {{ background: #f8fafc; border-left: 3px solid #64748b; padding: 8px 14px; margin: 12px 0; }}
  .disclaimer {{ background: #f1f5f9; border-left: 4px solid #475569; padding: 12px 16px; margin-top: 28px; font-size: 0.9rem; }}
</style>
</head>
<body>
  <div class="disclaimer">
    <strong>Retrospective Research Report:</strong> Dataset <code>{html.escape(source_label)}</code>
    &middot; Python {html.escape(prov['python'])} &middot; SciPy {html.escape(prov['scipy'])}
  </div>
  {"".join(body_paragraphs)}
</body>
</html>
"""
