"""Offline & Continuous Retrospective ML Research Runner (`run_ml_analysis.py`).

Evaluates all registered ML/DL model families chronologically out-of-sample,
records calibration/Brier/LogLoss/ECE/N_eff metrics into the persistent MLOps
Evaluation Ledger, and exports structured JSON + Markdown research reports.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Optional

import pandas as pd

from analytics.ml_deep_analyzer import run_deep_ml_evaluation_analysis
from core.ingest import make_synthetic_history, normalize_records, read_uploaded_file
from core.validation import validate_records
from database.connection import get_db_path, scoped_connection
from database.repository import load_all_records


def load_analysis_dataset(
    source: str = "auto",
    csv_path: Optional[str] = None,
    channel_id: Optional[str] = None,
) -> tuple[pd.DataFrame, str]:
    """Load validated historical records from DuckDB, CSV/Parquet file, or synthetic fallback."""
    if source == "csv" or csv_path:
        if not csv_path:
            raise ValueError("--csv PATH is required when --source=csv")
        p = Path(csv_path)
        with p.open("rb") as fh:
            raw = read_uploaded_file(fh, p.name)
        norm, _ = normalize_records(raw, default_channel_id=channel_id or "uploaded_csv")
        clean, _, _ = validate_records(norm)
        return clean, f"file:{p.name}"

    if source in {"auto", "db"}:
        db_p = get_db_path()
        if db_p.exists():
            with scoped_connection(db_p, read_only=True, timeout=5.0) as conn:
                df = load_all_records(conn)
            if channel_id and not df.empty:
                df = df[df["channel_id"] == channel_id].reset_index(drop=True)
            if len(df) >= 80:
                norm, _ = normalize_records(df)
                clean, _, _ = validate_records(norm)
                if len(clean) >= 80:
                    return clean, f"duckdb:{db_p.name} (n={len(clean)})"
        if source == "db":
            raise ValueError(f"Insufficient validated DuckDB records (< 80) in {db_p} for --source db")

    synth = make_synthetic_history(n=300, seed=42, channel_id=channel_id or "synthetic_rng")
    norm, _ = normalize_records(synth)
    clean, _, _ = validate_records(norm)
    return clean, "synthetic_rng(n=300)"


def format_markdown_report(result: dict[str, Any], source_desc: str) -> str:
    lines = [
        "# WinGo Analytics — Retrospective ML & Calibration Research Report",
        "",
        f"- **Generated UTC:** {datetime.now(timezone.utc).isoformat()}",
        f"- **Dataset Source:** `{source_desc}`",
        f"- **Scope Notice:** {result.get('disclaimer', 'Retrospective chronological evaluation only.')}",
        f"- **Sample Sizes:** total={result.get('n_total_records')}, post_warmup={result.get('n_post_warmup')}, "
        f"train={result.get('train_n')}, cal={result.get('cal_n')}, holdout={result.get('eval_n')}",
        f"- **Best Calibrated Brier Model:** `{result.get('best_model')}`",
        f"- **Effective Independent Models (N_eff):** {result.get('independence', {}).get('n_eff', 'N/A')} / {result.get('independence', {}).get('nominal_models', 0)}",
        "",
        "## Model Comparison (Calibrated Out-of-Sample Holdout)",
        "",
        "| Model | Category | Device | Accuracy | F1 | Brier | Log Loss | ECE | Gate |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for m in result.get("models", []):
        lines.append(
            f"| {m['model_name']} | {m['category']} | `{m['executed_device']}` | "
            f"{m['accuracy']:.1%} | {m['f1']:.3f} | {m['brier']:.4f} | {m['log_loss']:.4f} | "
            f"{m['ece']:.4f} | {m['validation_status']} |"
        )
    lines.extend(["", "## Ensembles vs Random Walk Null", ""])
    for ename, em in (result.get("ensembles") or {}).items():
        lines.append(
            f"- **{ename}:** Acc={em['accuracy']:.1%}, Brier={em['brier']:.4f}, LogLoss={em['log_loss']:.4f}, ECE={em['ece']:.4f}"
        )
    return "\n".join(lines) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="WinGo Analytics retrospective ML research benchmark")
    parser.add_argument("--source", default="auto", choices=["auto", "db", "csv", "synthetic"])
    parser.add_argument("--csv", default=None)
    parser.add_argument("--channel", default=None)
    parser.add_argument("--tier", default="fast", choices=["fast", "standard", "scaled_high"])
    parser.add_argument("--calibration", default="temperature", choices=["temperature", "platt", "isotonic", "none"])
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--all-models", action="store_true")
    parser.add_argument("--out-dir", default="exports/ml_reports")
    args = parser.parse_args(argv)

    df, src_desc = load_analysis_dataset(args.source, args.csv, args.channel)
    res = run_deep_ml_evaluation_analysis(
        df,
        scale_tier="standard" if args.all_models and args.tier == "fast" else args.tier,
        calibration_method=args.calibration,
        prefer_gpu=not args.cpu_only,
    )
    if res.get("status") != "completed":
        print(f"[ERROR] Evaluation incomplete: {res}", file=sys.stderr)
        return 1

    try:
        from database.repository import compute_dataframe_sha256
        from mlops.evaluation_ledger import EvaluationLedger

        EvaluationLedger().record_benchmark_results(
            res,
            dataset_hash=compute_dataframe_sha256(df),
            channel_id=str(args.channel or "default"),
        )
    except Exception as exc:
        print(f"[WARN] Skipped persistent ledger recording: {exc}", file=sys.stderr)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    md_path = out_dir / f"ml_research_{ts_tag}.md"
    json_path = out_dir / f"ml_research_{ts_tag}.json"

    md_text = format_markdown_report(res, src_desc)
    md_path.write_text(md_text, encoding="utf-8")

    serializable = {k: v for k, v in res.items() if k != "fitted_models"}
    json_path.write_text(json.dumps(serializable, indent=2, default=str), encoding="utf-8")

    print(md_text)
    print(f"Reports saved to: {md_path} and {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
