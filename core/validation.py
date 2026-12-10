from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .config import BIG_SMALL_BY_NUMBER
from .temporal import (
    annotate_contiguity,
    extract_period_counter as _extract_period_counter,
    order_records_chronologically,
    sort_key_for_period as _sort_key_for_period,
    split_contiguous_blocks,
)

__all__ = [
    "validate_records",
    "annotate_contiguity",
    "order_records_chronologically",
    "split_contiguous_blocks",
    "_extract_period_counter",
    "_sort_key_for_period",
]


def validate_records(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Validate records, flag conflicting duplicates, compute contiguity, and return quality summary.

    Period IDs are treated strictly as opaque draw identifiers. Contiguity masks
    (`contig_segment_id`, `is_contiguous_prev`) prevent transitions or streaks from spanning
    channel changes, date rollovers, or missing-round outages.
    """
    work = frame.reset_index(drop=True)
    issues: list[dict[str, Any]] = []

    if "channel_id" not in work.columns:
        work["channel_id"] = "default"
    else:
        work["channel_id"] = work["channel_id"].fillna("default").astype(str).str.strip()
        work.loc[work["channel_id"] == "", "channel_id"] = "default"

    missing_period = work["period"].isna() | work["period"].astype("string").str.strip().eq("")
    for idx in work.index[missing_period]:
        issues.append({"row": int(idx) + 1, "period": "", "severity": "error", "issue": "Missing period ID"})

    missing_number = work["number"].isna()
    for idx in work.index[missing_number]:
        issues.append({
            "row": int(idx) + 1,
            "period": str(work.at[idx, "period"]),
            "severity": "error",
            "issue": "Number missing or outside 0–9",
        })

    # Duplicate detection keyed on (channel_id, period), distinguishing identical replays vs value conflicts
    exact_dups = 0
    conflict_dups = 0
    duplicate_mask = pd.Series(False, index=work.index)
    valid_key_mask = ~missing_period
    seen_first: dict[tuple[str, str], tuple[Any, Any, str]] = {}
    for idx in work.index[valid_key_mask]:
        key = (str(work.at[idx, "channel_id"]), str(work.at[idx, "period"]).strip())
        num_val = None if pd.isna(work.at[idx, "number"]) else int(work.at[idx, "number"])
        bs_val = None if ("big_small" not in work.columns or pd.isna(work.at[idx, "big_small"])) else str(work.at[idx, "big_small"])
        col_val = "" if ("colors" not in work.columns or pd.isna(work.at[idx, "colors"])) else str(work.at[idx, "colors"])
        sig = (num_val, bs_val, col_val)
        if key not in seen_first:
            seen_first[key] = sig
        else:
            duplicate_mask.at[idx] = True
            if seen_first[key] != sig:
                conflict_dups += 1
                issues.append({
                    "row": int(idx) + 1,
                    "period": key[1],
                    "severity": "error",
                    "issue": (
                        f"Conflicting duplicate for ({key[0]}, {key[1]}): "
                        f"existing={seen_first[key]} vs incoming={sig}"
                    ),
                })
            else:
                exact_dups += 1
                issues.append({
                    "row": int(idx) + 1,
                    "period": key[1],
                    "severity": "warning",
                    "issue": "Duplicate period ID (identical replay excluded)",
                })

    # Unrecognized Big/Small tokens (via _raw_big_small when normalized, else direct column check)
    if "_raw_big_small" in work.columns and "big_small" in work.columns:
        raw_bs_present = work["_raw_big_small"].notna()
        mapped_missing = work["big_small"].isna()
        invalid_bs = raw_bs_present & mapped_missing
    elif "big_small" in work.columns:
        invalid_bs = work["big_small"].notna() & ~work["big_small"].isin(["Big", "Small"])
    else:
        invalid_bs = pd.Series(False, index=work.index)
    invalid_bs_count = int(invalid_bs.sum())
    for idx in work.index[invalid_bs]:
        issues.append({
            "row": int(idx) + 1,
            "period": str(work.at[idx, "period"]),
            "severity": "warning",
            "issue": "Unrecognized Big/Small value",
        })

    # Unrecognized colour tokens
    invalid_colour_count = 0
    if "_invalid_color_tokens" in work.columns:
        bad_col_mask = work["_invalid_color_tokens"].fillna("").astype(str).str.len() > 0
        invalid_colour_count = int(bad_col_mask.sum())
        for idx in work.index[bad_col_mask]:
            issues.append({
                "row": int(idx) + 1,
                "period": str(work.at[idx, "period"]),
                "severity": "warning",
                "issue": f"Unrecognized colour token(s): {work.at[idx, '_invalid_color_tokens']}",
            })

    # Mapping mismatch against BIG_SMALL_BY_NUMBER (cast via str to avoid pd.NA boolean ambiguity)
    known_bs = work["number"].map(BIG_SMALL_BY_NUMBER)
    if "big_small" in work.columns:
        mismatch = (
            work["big_small"].notna()
            & known_bs.notna()
            & work["big_small"].astype(str).ne(known_bs.astype(str))
        ).fillna(False).astype(bool)
    else:
        mismatch = pd.Series(False, index=work.index)
    mismatch_count = int(mismatch.sum())
    for idx in work.index[mismatch]:
        issues.append({
            "row": int(idx) + 1,
            "period": str(work.at[idx, "period"]),
            "severity": "warning",
            "issue": "Recorded Big/Small conflicts with configured 0–4 Small / 5–9 Big rule",
        })

    valid_mask = (~missing_period) & (~missing_number) & (~duplicate_mask)
    usable = work.loc[valid_mask].copy()

    # Canonical chronological sorting without letting missing timestamps scramble records
    usable, sort_method, missing_ts_count = order_records_chronologically(usable)
    if sort_method == "hybrid_period_timestamp" and missing_ts_count > 0:
        issues.append({
            "row": 0,
            "period": "",
            "severity": "warning",
            "issue": f"{missing_ts_count} usable row(s) lack timestamps; partial timestamp + period fallback ordering used.",
        })

    # Sequence gap & contiguity calculation per channel (unified with split_contiguous_blocks)
    n_u = len(usable)
    seg_ids, is_contig_prev, gap_issues, gap_stats = annotate_contiguity(usable)
    issues.extend(gap_issues)
    missing_periods_count = gap_stats["missing_periods_count"]
    sequence_gaps_count = gap_stats["sequence_gaps_count"]
    boundary_breaks_count = gap_stats["boundary_breaks_count"]

    if n_u > 0:
        usable["contig_segment_id"] = seg_ids
        usable["is_contiguous_prev"] = is_contig_prev
    else:
        usable["contig_segment_id"] = pd.Series(dtype=int)
        usable["is_contiguous_prev"] = pd.Series(dtype=bool)

    # Remove internal scratch columns before returning validated clean records
    usable = usable.drop(
        columns=["_raw_period", "_raw_number", "_raw_big_small", "_raw_colors", "_invalid_color_tokens"],
        errors="ignore",
    )

    issue_frame = pd.DataFrame(issues, columns=["row", "period", "severity", "issue"])
    dq_score = round((len(usable) / len(work) * 100), 2) if len(work) > 0 else 0.0
    channels_present = sorted(usable["channel_id"].astype(str).unique().tolist()) if n_u > 0 else []
    contiguous_segments = int(len(np.unique(seg_ids))) if n_u > 0 else 0

    summary: dict[str, Any] = {
        "rows_uploaded": int(len(work)),
        "rows_usable": int(len(usable)),
        "rows_excluded": int(len(work) - len(usable)),
        "quality_score": dq_score,
        "errors": int(sum(i["severity"] == "error" for i in issues)),
        "warnings": int(sum(i["severity"] == "warning" for i in issues)),
        "unique_periods": int(usable[["channel_id", "period"]].drop_duplicates().shape[0]) if n_u else 0,
        "duplicate_periods_count": int(exact_dups + conflict_dups),
        "exact_duplicates_count": int(exact_dups),
        "conflicting_duplicates_count": int(conflict_dups),
        "missing_periods_count": int(missing_periods_count),
        "sequence_gaps_count": int(sequence_gaps_count),
        "boundary_breaks_count": int(boundary_breaks_count),
        "contiguous_segments": int(contiguous_segments),
        "effective_transitions": int(np.sum(is_contig_prev)) if n_u > 1 else 0,
        "big_small_mismatches_count": int(mismatch_count),
        "invalid_big_small_count": int(invalid_bs_count),
        "invalid_colour_tokens_count": int(invalid_colour_count),
        "missing_timestamps_count": int(missing_ts_count),
        "channels_present": channels_present,
        "sort_method": sort_method,
        "mapping_note": "Big/Small mapping (0-4 Small, 5-9 Big) must be verified against source game documentation.",
    }
    return usable, issue_frame, summary
