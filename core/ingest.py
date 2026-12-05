from __future__ import annotations

import io
import re
from typing import BinaryIO, Optional

import pandas as pd

ALIASES: dict[str, set[str]] = {
    "channel_id": {"channel_id", "channel", "type_id", "game_type", "table_id"},
    "period": {"period", "period_id", "issue", "issue_no", "round", "round_id", "serial", "serial_no"},
    "number": {"number", "digit", "result", "winning_number"},
    "big_small": {"big_small", "big_small_", "big/small", "size", "bs", "result_size"},
    "colors": {"color", "colour", "colors", "colours"},
    "timestamp": {"timestamp", "time", "created_at", "draw_time", "event_time_utc", "service_time"},
}

VALID_COLOUR_TOKENS: tuple[str, ...] = ("red", "green", "violet")


def _clean_header(value: object) -> str:
    text = str(value).strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def _canonicalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Rename known column aliases and coalesce any colliding columns cleanly."""
    grouped: dict[str, list[str]] = {}
    passthrough: list[str] = []
    seen_targets: set[str] = set()

    for col in frame.columns:
        clean = _clean_header(col)
        matched_target: Optional[str] = None
        for canonical, aliases in ALIASES.items():
            if clean in aliases:
                matched_target = canonical
                break
        if matched_target is not None:
            grouped.setdefault(matched_target, []).append(col)
            seen_targets.add(matched_target)
        else:
            passthrough.append(col)

    out = frame[passthrough].copy() if passthrough else pd.DataFrame(index=frame.index)
    coalesced_notes: list[str] = []

    for canonical, source_cols in grouped.items():
        if len(source_cols) == 1:
            out[canonical] = frame[source_cols[0]]
        else:
            merged = frame[source_cols[0]].astype("string")
            merged = merged.where(merged.notna() & merged.str.strip().ne(""), pd.NA)
            for extra_col in source_cols[1:]:
                cand = frame[extra_col].astype("string")
                cand = cand.where(cand.notna() & cand.str.strip().ne(""), pd.NA)
                merged = merged.combine_first(cand)
            out[canonical] = merged
            coalesced_notes.append(f"Coalesced duplicate alias columns {source_cols} -> '{canonical}'")

    # Put canonical columns in deterministic order ahead of extra metadata columns
    ordered_canonical = [c for c in ("channel_id", "period", "timestamp", "number", "big_small", "colors") if c in out.columns]
    extra_cols = [c for c in out.columns if c not in ordered_canonical]
    out = out[ordered_canonical + extra_cols]
    out.attrs["_coalesced_columns"] = coalesced_notes
    return out


def _normalize_colour_cell(raw_value: object) -> tuple[str, list[str]]:
    """Normalize valid colour tokens ('red', 'green', 'violet') and report invalid ones."""
    if raw_value is None or (isinstance(raw_value, float) and pd.isna(raw_value)) or pd.isna(raw_value):
        return "", []
    text = str(raw_value).strip().lower()
    if not text or text in {"nan", "none", "<na>"}:
        return "", []
    raw_tokens = [tok.strip() for tok in re.split(r"[|,;/+&]+", text) if tok.strip()]
    valid: list[str] = []
    invalid: list[str] = []
    for tok in raw_tokens:
        if tok in VALID_COLOUR_TOKENS:
            if tok not in valid:
                valid.append(tok)
        else:
            invalid.append(tok)
    canonical_order = [c for c in VALID_COLOUR_TOKENS if c in valid]
    return "|".join(canonical_order), invalid


def read_uploaded_file(uploaded_file: BinaryIO, filename: str) -> pd.DataFrame:
    """Read CSV, Excel, or Parquet content from an uploaded binary stream."""
    suffix = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    content = uploaded_file.read()
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)
    if suffix in {"xlsx", "xls"}:
        frame = pd.read_excel(io.BytesIO(content), dtype=str)
    elif suffix in {"csv", "txt"}:
        frame = pd.read_csv(io.BytesIO(content), sep=None, engine="python", dtype=str)
    elif suffix == "parquet":
        frame = pd.read_parquet(io.BytesIO(content))
    else:
        raise ValueError("Supported formats are .csv, .xlsx, .xls, and .parquet")
    return _canonicalize_columns(frame)


def normalize_records(
    raw: pd.DataFrame,
    default_channel_id: Optional[str] = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Normalize uploaded field formats without concealing source anomalies."""
    frame = _canonicalize_columns(raw.copy())
    notes: list[str] = list(frame.attrs.get("_coalesced_columns", []))

    if "period" not in frame.columns:
        raise ValueError("A period/serial-number column is required.")
    if "number" not in frame.columns:
        raise ValueError("A number/digit column is required.")

    raw_period = frame["period"].astype("string").str.strip()
    frame["period"] = raw_period.where(raw_period.notna() & raw_period.ne(""), pd.NA)

    if "channel_id" in frame.columns:
        raw_ch = frame["channel_id"].astype("string").str.strip()
        fallback = default_channel_id or "default"
        frame["channel_id"] = raw_ch.where(raw_ch.notna() & raw_ch.ne(""), fallback).astype(str)
    else:
        if default_channel_id:
            frame["channel_id"] = str(default_channel_id)
        else:
            p_str = frame["period"].fillna("").astype(str)
            inferred = pd.Series("default", index=frame.index, dtype="object")
            inferred = inferred.where(~p_str.str.startswith("SYNTH"), "synthetic_rng")
            inferred = inferred.where(~p_str.str.startswith("SIM-"), "simulation_fallback")
            frame["channel_id"] = inferred

    numeric = pd.to_numeric(frame["number"], errors="coerce")
    valid_int = numeric.notna() & (numeric % 1 == 0) & numeric.between(0, 9)
    frame["number"] = numeric.where(valid_int).astype("Int64")

    if "big_small" not in frame.columns:
        frame["_raw_big_small"] = pd.NA
        frame["big_small"] = pd.NA
        notes.append("No Big/Small column found; only number-level analyses are available.")
    else:
        raw_bs_clean = frame["big_small"].astype("string").str.strip()
        raw_bs_lower = raw_bs_clean.str.lower()
        non_empty_bs = raw_bs_clean.notna() & raw_bs_lower.ne("") & ~raw_bs_lower.isin(["nan", "none", "<na>"])
        unknown = non_empty_bs & ~raw_bs_lower.isin(["big", "small"])
        if unknown.any():
            notes.append(f"{int(unknown.sum())} unrecognized Big/Small value(s) were flagged and excluded from Big/Small analysis.")
        frame["_raw_big_small"] = raw_bs_clean.where(non_empty_bs, pd.NA)
        frame["big_small"] = raw_bs_lower.map({"big": "Big", "small": "Small"})

    if "colors" not in frame.columns:
        frame["colors"] = ""
        frame["_invalid_color_tokens"] = ""
        notes.append("No colour column found; colour analysis is unavailable.")
    else:
        parsed_pairs = [_normalize_colour_cell(val) for val in frame["colors"].tolist()]
        frame["colors"] = [p[0] for p in parsed_pairs]
        invalid_tokens = ["|".join(p[1]) for p in parsed_pairs]
        frame["_invalid_color_tokens"] = invalid_tokens
        bad_rows = sum(1 for tok in invalid_tokens if tok)
        if bad_rows > 0:
            notes.append(f"{bad_rows} row(s) contained unrecognized colour token(s) outside {{red, green, violet}}.")

    if "timestamp" in frame.columns:
        raw_ts = frame["timestamp"].astype("string").str.strip()
        has_raw_ts = raw_ts.notna() & raw_ts.ne("") & ~raw_ts.str.lower().isin(["nan", "none", "<na>", "nat"])
        parsed_ts = pd.to_datetime(frame["timestamp"], errors="coerce", utc=True, format="mixed")
        parse_err_count = int((has_raw_ts & parsed_ts.isna()).sum())
        if parse_err_count > 0:
            notes.append(f"{parse_err_count} timestamp value(s) could not be parsed as UTC timestamps.")
        frame["timestamp"] = parsed_ts
        frame.attrs["_timestamp_parse_errors"] = parse_err_count
        frame.attrs["_timestamp_supplied"] = True
    else:
        frame["timestamp"] = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
        frame.attrs["_timestamp_parse_errors"] = 0
        frame.attrs["_timestamp_supplied"] = False

    return frame, notes


def make_synthetic_history(
    n: int = 1000,
    seed: int = 42,
    channel_id: str = "synthetic_rng",
) -> pd.DataFrame:
    """Create clearly labeled synthetic independent uniform draws for null benchmarking."""
    import numpy as np

    rng = np.random.default_rng(seed)
    digits = rng.integers(0, 10, size=n)
    colour_map = {
        0: "red|violet",
        1: "green",
        2: "red",
        3: "green",
        4: "red",
        5: "green|violet",
        6: "red",
        7: "green",
        8: "red",
        9: "green",
    }
    records = [
        {
            "channel_id": channel_id,
            "period": f"SYNTH-{i:07d}",
            "number": int(digit),
            "big_small": "Small" if int(digit) <= 4 else "Big",
            "colors": colour_map[int(digit)],
        }
        for i, digit in enumerate(digits, start=1)
    ]
    return pd.DataFrame(records)
