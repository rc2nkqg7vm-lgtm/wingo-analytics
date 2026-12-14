"""Canonical temporal ordering, date-rollover parsing, and sequence contiguity helpers."""

from __future__ import annotations

import datetime as dt
import re
from typing import Any, Optional

import numpy as np
import pandas as pd

_PREFIXED_COUNTER_RE = re.compile(r"^(.*-)(\d+)$")
_YAARWIN_PERIOD_RE = re.compile(r"^(\d{8})(1000[1235])(\d{4})$")

# Daily draw count before midnight counter reset for each YaarWin series code
YAARWIN_DAILY_MAX_DRAWS: dict[str, int] = {
    "10005": 2880,  # 30-second WinGo (86400 / 30)
    "10001": 1440,  # 1-minute WinGo (86400 / 60)
    "10002": 480,   # 3-minute WinGo (86400 / 180)
    "10003": 288,   # 5-minute WinGo (86400 / 300)
}


def parse_yaarwin_period(period: object) -> Optional[tuple[dt.date, str, int, int]]:
    """Parse 17-digit YaarWin period IDs (``YYYYMMDD`` + ``1000X`` + ``NNNN``).

    Returns ``(draw_date, series_code, draw_index, daily_max_draws)`` when valid,
    or ``None`` for non-YaarWin or opaque period IDs.
    """
    text = str(period or "").strip()
    m = _YAARWIN_PERIOD_RE.match(text)
    if not m:
        return None
    date_part, series_code, seq_part = m.groups()
    try:
        year = int(date_part[:4])
        month = int(date_part[4:6])
        day = int(date_part[6:8])
        if not (2000 <= year <= 2099):
            return None
        draw_date = dt.date(year, month, day)
    except ValueError:
        return None
    daily_max = YAARWIN_DAILY_MAX_DRAWS[series_code]
    seq = int(seq_part)
    if not (1 <= seq <= daily_max):
        return None
    return draw_date, series_code, seq, daily_max


from core.rust_accel import HAS_WINGO_RUST, wingo_rs


def advance_yaarwin_period(period: object, steps: int = 1) -> Optional[str]:
    """Advance (or rewind if ``steps < 0``) a YaarWin period across daily rollovers.

    Handles exact midnight transitions cleanly, e.g.:
    ``20261111100052880`` + 1 -> ``20261112100050001``.
    """
    if HAS_WINGO_RUST and wingo_rs is not None:
        return wingo_rs.advance_yaarwin_period_py(str(period or ""), int(steps))
    parsed = parse_yaarwin_period(period)
    if parsed is None:
        return None
    draw_date, series_code, seq, daily_max = parsed
    zero_based = (seq - 1) + int(steps)
    day_delta, new_zero = divmod(zero_based, daily_max)
    new_date = draw_date + dt.timedelta(days=day_delta)
    return f"{new_date.strftime('%Y%m%d')}{series_code}{new_zero + 1:04d}"


def yaarwin_period_distance(prev_period: object, curr_period: object) -> Optional[int]:
    """Return signed draw-step delta between two YaarWin periods of the same series."""
    p1 = parse_yaarwin_period(prev_period)
    p2 = parse_yaarwin_period(curr_period)
    if p1 is None or p2 is None:
        return None
    d1, s1, n1, m1 = p1
    d2, s2, n2, _ = p2
    if s1 != s2:
        return None
    return (d2 - d1).days * m1 + (n2 - n1)


def parse_period_id(period: object) -> tuple[str, Optional[str], Optional[int]]:
    """Decompose a period identifier into `(base_prefix, yyyymmdd_date, numeric_counter)`.

    Recognizes embedded ``YYYYMMDD`` calendar prefixes when followed by at least 2
    draw-counter digits (e.g. ``2026111210000001`` or ``SIM-202611101916``) so
    midnight date rollovers reset sequence contiguity cleanly without inflating
    missing-period gap counts.
    """
    text = str(period or "").strip()
    if not text:
        return "", None, None

    if text.isdigit():
        base_prefix, digits = "", text
    else:
        match = _PREFIXED_COUNTER_RE.match(text)
        if not match:
            return text, None, None
        base_prefix, digits = match.group(1), match.group(2)

    if len(digits) >= 10:
        try:
            year = int(digits[:4])
            month = int(digits[4:6])
            day = int(digits[6:8])
            if 2000 <= year <= 2099:
                dt.date(year, month, day)
                return base_prefix, digits[:8], int(digits[8:])
        except ValueError:
            pass

    return base_prefix, None, int(digits)


def extract_period_counter(period: object) -> tuple[str, Optional[int]]:
    """Return `(date_scoped_prefix, numeric_counter)` without inferring wall-clock time."""
    base_prefix, date_str, num = parse_period_id(period)
    if num is None:
        return base_prefix, None
    return f"{base_prefix}{date_str or ''}", num


def sort_key_for_period(period: object) -> tuple[int, str, str, int, str]:
    """Return a deterministic sort tuple respecting prefixes, YYYYMMDD rollovers, and integer counters."""
    base_prefix, date_str, num = parse_period_id(period)
    if num is not None:
        return (0, base_prefix, date_str or "", num, str(period))
    return (1, str(period), "", 0, "")


def order_records_chronologically(df: pd.DataFrame) -> tuple[pd.DataFrame, str, int]:
    """Return a chronologically ordered copy of *df* along with `(sort_method, missing_ts_count)`.

    Enforces channel partitioning and `_has_ts_rank` so a single missing timestamp
    never scrambles either parseable counters or opaque period identifiers.
    """
    if df is None or df.empty:
        return (df.copy() if df is not None else pd.DataFrame()), "none", 0

    work = df.copy()
    ts_col = (
        "timestamp"
        if "timestamp" in work.columns
        else ("event_time_utc" if "event_time_utc" in work.columns else None)
    )

    if ts_col is not None:
        if pd.api.types.is_datetime64_any_dtype(work[ts_col]):
            ts_series = work[ts_col]
        else:
            ts_series = pd.to_datetime(work[ts_col], utc=True, errors="coerce", format="mixed")
        missing_ts_count = int(ts_series.isna().sum())
        has_any_ts = bool(ts_series.notna().any())
        has_all_ts = bool(ts_series.notna().all())
    else:
        ts_series = None
        missing_ts_count = 0
        has_any_ts = False
        has_all_ts = False

    work["_ch_sort"] = work["channel_id"].astype(str) if "channel_id" in work.columns else "default"
    work["_orig_order"] = np.arange(len(work), dtype=int)
    p_keys = [sort_key_for_period(p) for p in work["period"].tolist()] if "period" in work.columns else [(1, "", "", 0, "")] * len(work)
    work["_p_sort_key"] = p_keys
    all_structured = all(k[0] == 0 for k in p_keys)

    if has_all_ts and ts_series is not None:
        work["_ts_sort"] = ts_series
        work = work.sort_values(["_ch_sort", "_ts_sort", "_p_sort_key", "_orig_order"], kind="stable")
        sort_method = "timestamp"
    elif has_any_ts and ts_series is not None:
        work["_ts_sort"] = ts_series
        work["_has_ts_rank"] = (~ts_series.notna()).astype(int)
        if all_structured:
            sort_cols = ["_ch_sort", "_p_sort_key", "_has_ts_rank", "_ts_sort", "_orig_order"]
        else:
            sort_cols = ["_ch_sort", "_has_ts_rank", "_ts_sort", "_p_sort_key", "_orig_order"]
        work = work.sort_values(sort_cols, kind="stable")
        sort_method = "hybrid_period_timestamp"
    else:
        work = work.sort_values(["_ch_sort", "_p_sort_key", "_orig_order"], kind="stable")
        sort_method = "channel + opaque period counter"

    work = work.drop(
        columns=["_ch_sort", "_orig_order", "_p_sort_key", "_ts_sort", "_has_ts_rank"],
        errors="ignore",
    )
    return work.reset_index(drop=True), sort_method, missing_ts_count


def annotate_contiguity(
    frame: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, int]]:
    """Compute unified contiguity segment IDs, transition flags, gap issues, and counters.

    Shared by both ``validate_records`` and ``split_contiguous_blocks`` so pre-validated
    and raw frames follow the exact same contiguity boundaries.
    """
    n = len(frame)
    if n == 0:
        return (
            np.empty(0, dtype=int),
            np.empty(0, dtype=bool),
            [],
            {
                "missing_periods_count": 0,
                "sequence_gaps_count": 0,
                "boundary_breaks_count": 0,
            },
        )

    seg_ids = np.ones(n, dtype=int)
    is_contig_prev = np.zeros(n, dtype=bool)
    issues: list[dict[str, Any]] = []
    missing_periods_count = 0
    sequence_gaps_count = 0
    boundary_breaks_count = 0

    if n >= 2:
        has_ch = "channel_id" in frame.columns
        has_p = "period" in frame.columns
        channels = frame["channel_id"].astype(str).tolist() if has_ch else ["default"] * n
        periods = frame["period"].astype(str).tolist() if has_p else [""] * n
        counters = [extract_period_counter(p) for p in periods] if has_p else [("", None)] * n

        curr_seg = 1
        for i in range(1, n):
            if channels[i] != channels[i - 1]:
                curr_seg += 1
                boundary_breaks_count += 1
                is_contig_prev[i] = False
                seg_ids[i] = curr_seg
                issues.append({
                    "row": i + 1,
                    "period": periods[i],
                    "severity": "warning",
                    "issue": f"Channel transition from '{channels[i - 1]}' to '{channels[i]}' resets sequence contiguity.",
                })
                continue

            yw_delta = yaarwin_period_distance(periods[i - 1], periods[i])
            if yw_delta is not None:
                if yw_delta == 1:
                    is_contig_prev[i] = True
                elif 1 < yw_delta <= 10000:
                    gap = yw_delta - 1
                    missing_periods_count += gap
                    sequence_gaps_count += 1
                    curr_seg += 1
                    is_contig_prev[i] = False
                    issues.append({
                        "row": i + 1,
                        "period": periods[i],
                        "severity": "warning",
                        "issue": f"Sequence gap: {gap} missing period(s) between {periods[i - 1]} and {periods[i]}",
                    })
                else:
                    curr_seg += 1
                    boundary_breaks_count += 1
                    is_contig_prev[i] = False
                seg_ids[i] = curr_seg
                continue

            if parse_yaarwin_period(periods[i - 1]) is not None and parse_yaarwin_period(periods[i]) is not None:
                curr_seg += 1
                boundary_breaks_count += 1
                is_contig_prev[i] = False
                seg_ids[i] = curr_seg
                continue

            pref_prev, num_prev = counters[i - 1]
            pref_curr, num_curr = counters[i]
            if num_prev is not None and num_curr is not None:
                if pref_prev == pref_curr:
                    diff = num_curr - num_prev
                    if diff == 1:
                        is_contig_prev[i] = True
                    elif 1 < diff <= 10000:
                        gap = diff - 1
                        missing_periods_count += gap
                        sequence_gaps_count += 1
                        curr_seg += 1
                        is_contig_prev[i] = False
                        issues.append({
                            "row": i + 1,
                            "period": periods[i],
                            "severity": "warning",
                            "issue": f"Sequence gap: {gap} missing period(s) between {periods[i - 1]} and {periods[i]}",
                        })
                    else:
                        curr_seg += 1
                        boundary_breaks_count += 1
                        is_contig_prev[i] = False
                else:
                    # Calendar rollover or counter-prefix change resets contiguity cleanly without false gaps
                    curr_seg += 1
                    boundary_breaks_count += 1
                    is_contig_prev[i] = False
            elif num_prev is None and num_curr is None:
                # Opaque IDs without sequence counters within the same channel
                is_contig_prev[i] = True
            else:
                # Mixed numeric vs opaque ID format breaks sequence contiguity
                curr_seg += 1
                boundary_breaks_count += 1
                is_contig_prev[i] = False

            seg_ids[i] = curr_seg

    return (
        seg_ids,
        is_contig_prev,
        issues,
        {
            "missing_periods_count": missing_periods_count,
            "sequence_gaps_count": sequence_gaps_count,
            "boundary_breaks_count": boundary_breaks_count,
        },
    )


def split_contiguous_blocks(
    frame: pd.DataFrame,
    min_len: int = 1,
) -> list[pd.DataFrame]:
    """Split *frame* into strictly contiguous sub-segments respecting channels, rollovers, and period gaps."""
    if frame is None or frame.empty:
        return []

    if "contig_segment_id" in frame.columns:
        blocks: list[pd.DataFrame] = []
        for _, grp in frame.groupby("contig_segment_id", sort=False):
            if len(grp) >= min_len:
                blocks.append(grp.reset_index(drop=True))
        return blocks

    ordered, _, _ = order_records_chronologically(frame)
    seg_ids, _, _, _ = annotate_contiguity(ordered)
    work = ordered.reset_index(drop=True)
    blocks = []
    for seg_val in np.unique(seg_ids):
        sub = work.loc[seg_ids == seg_val].reset_index(drop=True)
        if len(sub) >= min_len:
            blocks.append(sub)
    return blocks
