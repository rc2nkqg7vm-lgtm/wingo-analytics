from __future__ import annotations

import io
import re
from typing import BinaryIO, Optional

import pandas as pd

from core.config import BIG_SMALL_BY_NUMBER, COLOURS_BY_NUMBER

ALIASES: dict[str, set[str]] = {
    "channel_id": {"channel_id", "channel", "type_id", "game_type", "table_id"},
    "period": {"period", "period_id", "issue", "issue_no", "round", "round_id", "serial", "serial_no"},
    "number": {"number", "digit", "result", "winning_number"},
    "big_small": {"big_small", "big_small_", "big/small", "size", "bs", "result_size"},
    "colors": {"color", "colour", "colors", "colours"},
    "timestamp": {"timestamp", "time", "created_at", "draw_time", "event_time_utc", "service_time"},
}

VALID_COLOUR_TOKENS: tuple[str, ...] = ("red", "green", "violet")
MAX_UPLOAD_BYTES: int = 25 * 1024 * 1024
MAX_UPLOAD_ROWS: int = 500_000
MAX_DECOMPRESSED_RATIO_BYTES: int = 150 * 1024 * 1024
_FORMULA_PREFIX_RE = re.compile(r"^[=+\-@\t\r\n]")


def sanitize_spreadsheet_cell(value: object) -> object:
    """Neutralize leading spreadsheet formula triggers on untrusted string cells."""
    if not isinstance(value, str):
        return value
    stripped = value.lstrip()
    if value and (_FORMULA_PREFIX_RE.match(value) or (stripped and _FORMULA_PREFIX_RE.match(stripped))):
        return f"'{value}"
    return value


def _clean_header(value: object) -> str:
    text = str(value).strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def _canonicalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Rename known column aliases and coalesce any colliding columns cleanly."""
    grouped: dict[str, list[str]] = {}
    passthrough: list[str] = []

    for col in frame.columns:
        clean = _clean_header(col)
        matched_target: Optional[str] = None
        for canonical, aliases in ALIASES.items():
            if clean in aliases:
                matched_target = canonical
                break
        if matched_target is not None:
            grouped.setdefault(matched_target, []).append(col)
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


def _clean_period_cell(raw_value: object) -> object:
    """Clean whitespace, leading '#', and Excel '.0' tails from period IDs."""
    if raw_value is None or pd.isna(raw_value):
        return pd.NA
    text = str(raw_value).strip()
    if not text or text.lower() in {"nan", "none", "<na>"}:
        return pd.NA
    if text.startswith("#"):
        text = text[1:].strip()
    if re.fullmatch(r"\d+\.0+", text):
        text = text.split(".", 1)[0]
    return text or pd.NA


def _extract_digit_cell(raw_value: object) -> Optional[int]:
    """Parse messy digit cells ('#0', '7.0', 'digit 5') while rejecting negatives or >9."""
    if raw_value is None or pd.isna(raw_value):
        return None
    if isinstance(raw_value, (int, float)) and not isinstance(raw_value, bool):
        try:
            fval = float(raw_value)
        except (TypeError, ValueError):
            return None
        if fval.is_integer() and 0 <= int(fval) <= 9:
            return int(fval)
        return None
    text = str(raw_value).strip()
    if not text or text.lower() in {"nan", "none", "<na>"}:
        return None
    if text.startswith("-"):
        return None
    cleaned = text.lstrip("#").strip()
    if re.fullmatch(r"\d+\.0+", cleaned):
        cleaned = cleaned.split(".", 1)[0]
    if re.fullmatch(r"\d+", cleaned):
        val = int(cleaned)
        return val if 0 <= val <= 9 else None
    matches = re.findall(r"(?<![\d\-])\d+(?![\d])", cleaned)
    if len(matches) == 1:
        val = int(matches[0])
        return val if 0 <= val <= 9 else None
    return None


def _normalize_big_small_cell(raw_value: object) -> tuple[Optional[str], object, bool]:
    """Normalize messy Big/Small values while preserving raw value and invalid-flag."""
    if raw_value is None or pd.isna(raw_value):
        return None, pd.NA, False
    text = str(raw_value).strip()
    low = text.lower()
    if not text or low in {"nan", "none", "<na>"}:
        return None, pd.NA, False
    token = re.split(r"[\s(/|,]+", low, maxsplit=1)[0].strip()
    if token in {"b", "big", "large", "hi", "high"}:
        return "Big", text, False
    if token in {"s", "small", "lo", "low"}:
        return "Small", text, False
    return None, text, True


def infer_channel_from_filename(filename: str) -> str:
    """Infer WinGo channel ID cleanly from an uploaded filename."""
    low = str(filename or "").lower()
    for pat, ch in (
        (r"(?:^|[_\-\s])1m(?:in)?(?:$|[_\-\s.])", "wingo_1m"),
        (r"(?:^|[_\-\s])3m(?:in)?(?:$|[_\-\s.])", "wingo_3m"),
        (r"(?:^|[_\-\s])5m(?:in)?(?:$|[_\-\s.])", "wingo_5m"),
        (r"(?:^|[_\-\s])30s(?:ec)?(?:$|[_\-\s.])", "wingo_30s"),
    ):
        if re.search(pat, low):
            return ch
    return "wingo_30s"


_COLOUR_ALIASES: dict[str, str] = {
    "r": "red",
    "red": "red",
    "🔴": "red",
    "g": "green",
    "green": "green",
    "🟢": "green",
    "v": "violet",
    "violet": "violet",
    "purple": "violet",
    "🟣": "violet",
}


def _normalize_colour_cell(raw_value: object) -> tuple[str, list[str]]:
    """Normalize messy colour tokens ('R', 'G', '🔴 + 🟣', 'red|violet') and flag unknown ones."""
    if raw_value is None or (isinstance(raw_value, float) and pd.isna(raw_value)) or pd.isna(raw_value):
        return "", []
    text = str(raw_value).strip().lower()
    if not text or text in {"nan", "none", "<na>"}:
        return "", []
    raw_tokens = [tok.strip() for tok in re.split(r"[|,;/+&\s]+", text) if tok.strip()]
    valid: list[str] = []
    invalid: list[str] = []
    for tok in raw_tokens:
        canon = _COLOUR_ALIASES.get(tok)
        if canon:
            if canon not in valid:
                valid.append(canon)
        else:
            invalid.append(tok)
    canonical_order = [c for c in VALID_COLOUR_TOKENS if c in valid]
    return "|".join(canonical_order), invalid


def _check_xlsx_zip_bomb(raw_bytes: bytes, max_uncompressed: int = MAX_DECOMPRESSED_RATIO_BYTES) -> None:
    """Reject compressed .xlsx ZIP containers whose actual decompressed payload exceeds safe limits."""
    import zipfile

    if not zipfile.is_zipfile(io.BytesIO(raw_bytes)):
        return
    total_uncompressed = 0
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        for info in zf.infolist():
            if info.file_size > max_uncompressed:
                raise ValueError(
                    f"Decompressed workbook payload ({info.file_size} bytes) exceeds safety limit."
                )
            with zf.open(info, "r") as member:
                while True:
                    chunk = member.read(65536)
                    if not chunk:
                        break
                    total_uncompressed += len(chunk)
                    if total_uncompressed > max_uncompressed:
                        raise ValueError(
                            f"Decompressed workbook payload exceeds safety limit ({max_uncompressed} bytes)."
                        )


def read_uploaded_file(uploaded_file: BinaryIO, filename: str, *, max_bytes: int = MAX_UPLOAD_BYTES) -> pd.DataFrame:
    """Read CSV, Excel, or Parquet content from an uploaded binary stream with size limits."""
    safe_name = str(filename or "").strip()
    suffix = safe_name.lower().rsplit(".", 1)[-1] if "." in safe_name else ""
    try:
        content = uploaded_file.read(max_bytes + 1)
    except TypeError:
        content = uploaded_file.read()
    if len(content) > max_bytes:
        raise ValueError(f"Uploaded file exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB).")
    if hasattr(uploaded_file, "seek"):
        try:
            uploaded_file.seek(0)
        except (io.UnsupportedOperation, OSError):
            pass
    if suffix in {"xlsx", "xls"}:
        if suffix == "xlsx":
            _check_xlsx_zip_bomb(content)
        frame = pd.read_excel(io.BytesIO(content), dtype=str, nrows=MAX_UPLOAD_ROWS + 1)
    elif suffix in {"csv", "txt"}:
        frame = pd.read_csv(io.BytesIO(content), sep=None, engine="python", dtype=str, nrows=MAX_UPLOAD_ROWS + 1)
    elif suffix == "parquet":
        import pyarrow.parquet as pq

        pq_file = pq.ParquetFile(io.BytesIO(content))
        if pq_file.metadata is not None and pq_file.metadata.num_rows > MAX_UPLOAD_ROWS:
            raise ValueError(f"Uploaded file exceeds maximum allowed row count ({MAX_UPLOAD_ROWS:,}).")
        frame = pq_file.read().to_pandas()
    else:
        raise ValueError("Supported formats are .csv, .xlsx, .xls, and .parquet")
    if len(frame) > MAX_UPLOAD_ROWS:
        raise ValueError(f"Uploaded file exceeds maximum allowed row count ({MAX_UPLOAD_ROWS:,}).")
    canonical = _canonicalize_columns(frame)
    for col in canonical.columns:
        if canonical[col].dtype == object or str(canonical[col].dtype) == "string":
            if col not in {"number", "timestamp"}:
                canonical[col] = canonical[col].map(sanitize_spreadsheet_cell)
    return canonical


_CANONICAL_COLOUR_FAST: dict[str, str] = {
    "red": "red",
    "green": "green",
    "violet": "violet",
    "red|violet": "red|violet",
    "green|violet": "green|violet",
    "r": "red",
    "g": "green",
    "v": "violet",
    "🔴": "red",
    "🟢": "green",
    "🟣": "violet",
}
_BS_FAST_MAP: dict[str, str] = {
    "b": "Big",
    "big": "Big",
    "large": "Big",
    "hi": "Big",
    "high": "Big",
    "s": "Small",
    "small": "Small",
    "lo": "Small",
    "low": "Small",
}
_DERIVED_COLOUR_BY_NUMBER: dict[int, str] = {k: "|".join(v) for k, v in COLOURS_BY_NUMBER.items()}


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

    frame["_raw_period"] = frame["period"].astype("string")
    raw_period = frame["_raw_period"].str.strip()
    non_empty_p = raw_period.notna() & raw_period.ne("") & ~raw_period.str.lower().isin(["nan", "none", "<na>"])
    cleaned_p = raw_period.where(non_empty_p, pd.NA)
    messy_p_mask = cleaned_p.notna() & (cleaned_p.str.startswith("#") | cleaned_p.str.contains(".", regex=False))
    if messy_p_mask.any():
        cleaned_p = cleaned_p.copy()
        cleaned_p.loc[messy_p_mask] = cleaned_p.loc[messy_p_mask].map(_clean_period_cell)
    frame["period"] = cleaned_p.astype("string")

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

    frame["_raw_number"] = frame["number"].astype("string")
    is_bool_val = frame["number"].map(lambda v: isinstance(v, bool)).fillna(False) | (
        frame["_raw_number"].str.strip().str.lower().isin(["true", "false"]).fillna(False)
    )
    numeric = pd.to_numeric(frame["number"], errors="coerce").where(~is_bool_val)
    valid_int = numeric.notna() & (numeric % 1 == 0) & numeric.between(0, 9)
    digits_series = numeric.where(valid_int).astype("Int64")
    fallback_num_mask = digits_series.isna() & numeric.isna() & ~is_bool_val & frame["_raw_number"].notna()
    if fallback_num_mask.any():
        for idx in frame.index[fallback_num_mask]:
            d = _extract_digit_cell(frame.at[idx, "number"])
            if d is not None:
                digits_series.at[idx] = d
    frame["number"] = digits_series
    valid_digit_mask = frame["number"].notna()

    if "big_small" not in frame.columns:
        frame["_raw_big_small"] = pd.NA
        derived_bs = frame["number"].map(BIG_SMALL_BY_NUMBER).astype("object")
        derived_bs = derived_bs.where(valid_digit_mask, pd.NA)
        frame["big_small"] = derived_bs
        auto_bs = int(valid_digit_mask.sum())
        if auto_bs > 0:
            notes.append(f"Auto-derived missing Big/Small values for {auto_bs} row(s) from canonical WinGo digit rules.")
    else:
        raw_bs_clean = frame["big_small"].astype("string").str.strip()
        raw_bs_lower = raw_bs_clean.str.lower()
        non_empty_bs = raw_bs_clean.notna() & raw_bs_lower.ne("") & ~raw_bs_lower.isin(["nan", "none", "<na>"])
        mapped_bs = raw_bs_lower.map(_BS_FAST_MAP).astype("object")
        raw_bs_col = raw_bs_clean.where(non_empty_bs, pd.NA).astype("object")
        needs_bs_fallback = non_empty_bs & mapped_bs.isna()
        unknown_bs_count = 0
        if needs_bs_fallback.any():
            for idx in frame.index[needs_bs_fallback]:
                canon_bs, raw_bs_txt, is_unk = _normalize_big_small_cell(frame.at[idx, "big_small"])
                raw_bs_col.at[idx] = raw_bs_txt
                if is_unk:
                    unknown_bs_count += 1
                elif canon_bs is not None:
                    mapped_bs.at[idx] = canon_bs
        if unknown_bs_count > 0:
            notes.append(f"{unknown_bs_count} unrecognized Big/Small value(s) were flagged and excluded from Big/Small analysis.")
        frame["_raw_big_small"] = raw_bs_col
        derive_bs_mask = valid_digit_mask & mapped_bs.isna() & raw_bs_col.isna()
        if derive_bs_mask.any():
            mapped_bs.loc[derive_bs_mask] = frame.loc[derive_bs_mask, "number"].map(BIG_SMALL_BY_NUMBER)
            notes.append(f"Auto-derived missing Big/Small values for {int(derive_bs_mask.sum())} row(s) from canonical WinGo digit rules.")
        frame["big_small"] = mapped_bs

    if "colors" not in frame.columns:
        frame["_raw_colors"] = ""
        frame["_invalid_color_tokens"] = ""
        derived_col = frame["number"].map(_DERIVED_COLOUR_BY_NUMBER).fillna("").astype(str)
        frame["colors"] = derived_col
        auto_col = int(valid_digit_mask.sum())
        if auto_col > 0:
            notes.append(f"Auto-derived missing Colour values for {auto_col} row(s) from canonical WinGo digit rules.")
    else:
        raw_col_str = frame["colors"].astype("string").fillna("")
        frame["_raw_colors"] = raw_col_str
        col_low = raw_col_str.str.strip().str.lower()
        non_empty_col = col_low.ne("") & ~col_low.isin(["nan", "none", "<na>"])
        fast_col = col_low.map(_CANONICAL_COLOUR_FAST)
        out_col = fast_col.fillna("")
        invalid_col = pd.Series("", index=frame.index, dtype="object")
        needs_col_fallback = non_empty_col & fast_col.isna()
        if needs_col_fallback.any():
            for idx in frame.index[needs_col_fallback]:
                c_val, inv_list = _normalize_colour_cell(raw_col_str.at[idx])
                out_col.at[idx] = c_val
                if inv_list:
                    invalid_col.at[idx] = "|".join(inv_list)
        bad_rows = int(invalid_col.ne("").sum())
        if bad_rows > 0:
            notes.append(f"{bad_rows} row(s) contained unrecognized colour token(s) outside {{red, green, violet}}.")
        derive_col_mask = valid_digit_mask & out_col.eq("") & invalid_col.eq("")
        if derive_col_mask.any():
            out_col = out_col.copy()
            out_col.loc[derive_col_mask] = frame.loc[derive_col_mask, "number"].map(_DERIVED_COLOUR_BY_NUMBER)
            notes.append(f"Auto-derived missing Colour values for {int(derive_col_mask.sum())} row(s) from canonical WinGo digit rules.")
        frame["colors"] = out_col.tolist()
        frame["_invalid_color_tokens"] = invalid_col.tolist()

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
