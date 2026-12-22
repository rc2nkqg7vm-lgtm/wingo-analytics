use std::collections::HashMap;
use std::io::Cursor;

use calamine::{Data, Reader, open_workbook_auto_from_rs};
use regex::Regex;
use std::sync::OnceLock;

use crate::types::{CanonicalRecord, CoreError, DrawColor, DrawSize, IngestIssue, IngestResult};

pub const MAX_UPLOAD_BYTES: usize = 25 * 1024 * 1024;
pub const MAX_UPLOAD_ROWS: usize = 500_000;

fn is_formula_trigger(ch: char) -> bool {
    matches!(ch, '=' | '+' | '-' | '@' | '\t' | '\r' | '\n')
}

pub fn sanitize_spreadsheet_cell(value: &str) -> String {
    if value.is_empty() {
        return String::new();
    }
    let first_trigger = value.chars().next().is_some_and(is_formula_trigger);
    let trimmed_trigger = value.trim_start().chars().next().is_some_and(is_formula_trigger);
    if first_trigger || trimmed_trigger {
        format!("'{value}")
    } else {
        value.to_string()
    }
}

pub fn clean_period_cell(raw: &str) -> Option<String> {
    static TAIL_DOT_ZERO_RE: OnceLock<Regex> = OnceLock::new();
    let re = TAIL_DOT_ZERO_RE.get_or_init(|| Regex::new(r"^([0-9]+)\.0+$").expect("valid regex"));

    let mut text = raw.trim().to_string();
    if text.is_empty() {
        return None;
    }
    let lower = text.to_ascii_lowercase();
    if matches!(lower.as_str(), "nan" | "none" | "<na>" | "null") {
        return None;
    }
    if let Some(rest) = text.strip_prefix('#') {
        text = rest.trim().to_string();
    }
    if let Some(caps) = re.captures(&text)
        && let Some(m) = caps.get(1)
    {
        text = m.as_str().to_string();
    }
    if text.is_empty() { None } else { Some(text) }
}

fn clean_header(raw: &str) -> String {
    let lower = raw.trim().to_ascii_lowercase();
    let mut out = String::with_capacity(lower.len());
    let mut last_underscore = true;
    for ch in lower.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
            last_underscore = false;
        } else if !last_underscore {
            out.push('_');
            last_underscore = true;
        }
    }
    out.trim_matches('_').to_string()
}

fn canonical_column(header: &str) -> Option<&'static str> {
    match clean_header(header).as_str() {
        "channel_id" | "channel" | "type_id" | "game_type" | "table_id" => Some("channel_id"),
        "period" | "period_id" | "issue" | "issue_no" | "round" | "round_id" | "serial"
        | "serial_no" => Some("period"),
        "number" | "digit" | "result" | "winning_number" => Some("number"),
        "big_small" | "big_small_" | "big_small_value" | "size" | "bs" | "result_size" => {
            Some("big_small")
        }
        "color" | "colour" | "colors" | "colours" => Some("colors"),
        "timestamp" | "time" | "created_at" | "draw_time" | "event_time_utc" | "service_time" => {
            Some("timestamp")
        }
        _ => None,
    }
}

fn parse_digit_cell(raw: &str) -> Option<u8> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("true") || trimmed.eq_ignore_ascii_case("false") {
        return None;
    }
    if let Ok(v) = trimmed.parse::<i64>() {
        return if (0..=9).contains(&v) { Some(v as u8) } else { None };
    }
    if let Ok(f) = trimmed.parse::<f64>()
        && f.is_finite()
        && f.fract().abs() < 1e-9
    {
        let iv = f as i64;
        if (0..=9).contains(&iv) {
            return Some(iv as u8);
        }
    }
    None
}

fn normalize_rows(
    headers: &[String],
    rows: Vec<Vec<String>>,
    default_channel_id: &str,
) -> Result<IngestResult, CoreError> {
    if rows.len() > MAX_UPLOAD_ROWS {
        return Err(CoreError::LimitExceeded(format!(
            "row count {} exceeds MAX_UPLOAD_ROWS ({})",
            rows.len(),
            MAX_UPLOAD_ROWS
        )));
    }

    let mut col_map: HashMap<&'static str, Vec<usize>> = HashMap::new();
    for (idx, h) in headers.iter().enumerate() {
        if let Some(canon) = canonical_column(h) {
            col_map.entry(canon).or_default().push(idx);
        }
    }

    let first_non_empty = |row: &[String], key: &str| -> String {
        if let Some(indices) = col_map.get(key) {
            for &idx in indices {
                if let Some(val) = row.get(idx) {
                    let t = val.trim();
                    if !t.is_empty() {
                        return t.to_string();
                    }
                }
            }
        }
        String::new()
    };

    let mut records = Vec::new();
    let mut issues = Vec::new();
    let mut seen: HashMap<(String, String), (u8, String, String)> = HashMap::new();
    let mut exact_duplicates = 0usize;
    let mut conflict_duplicates = 0usize;

    for (row_idx, row) in rows.iter().enumerate() {
        let row_num = row_idx + 1;
        let channel = {
            let ch = first_non_empty(row, "channel_id");
            if ch.is_empty() {
                default_channel_id.to_string()
            } else {
                ch
            }
        };

        let raw_period = first_non_empty(row, "period");
        let Some(period) = clean_period_cell(&raw_period) else {
            issues.push(IngestIssue {
                row: row_num,
                period: String::new(),
                severity: "error".into(),
                issue: "Missing period ID".into(),
            });
            continue;
        };

        let raw_num = first_non_empty(row, "number");
        let Some(num) = parse_digit_cell(&raw_num) else {
            issues.push(IngestIssue {
                row: row_num,
                period,
                severity: "error".into(),
                issue: "Number missing or outside 0–9".into(),
            });
            continue;
        };

        let bs_derived = DrawSize::from_digit(num).as_str().to_string();
        let raw_bs = first_non_empty(row, "big_small");
        let big_small = if raw_bs.is_empty() {
            bs_derived
        } else if raw_bs.eq_ignore_ascii_case("big") || raw_bs.eq_ignore_ascii_case("b") {
            "Big".to_string()
        } else if raw_bs.eq_ignore_ascii_case("small") || raw_bs.eq_ignore_ascii_case("s") {
            "Small".to_string()
        } else {
            issues.push(IngestIssue {
                row: row_num,
                period,
                severity: "error".into(),
                issue: format!("Unrecognized big_small token: {raw_bs}"),
            });
            continue;
        };

        let raw_colors = first_non_empty(row, "colors");
        let colors = if raw_colors.is_empty() {
            DrawColor::from_digit(num).as_str().to_string()
        } else {
            raw_colors
        };

        let key = (channel.clone(), period.clone());
        let sig = (num, big_small.clone(), colors.clone());
        if let Some(prev_sig) = seen.get(&key) {
            if prev_sig == &sig {
                exact_duplicates += 1;
                issues.push(IngestIssue {
                    row: row_num,
                    period,
                    severity: "warning".into(),
                    issue: "Duplicate period ID (identical replay excluded)".into(),
                });
            } else {
                conflict_duplicates += 1;
                issues.push(IngestIssue {
                    row: row_num,
                    period,
                    severity: "error".into(),
                    issue: format!(
                        "Conflicting duplicate for ({}, {}): existing={:?} vs incoming={:?}",
                        key.0, key.1, prev_sig, sig
                    ),
                });
            }
            continue;
        }
        seen.insert(key, sig);

        let raw_ts = first_non_empty(row, "timestamp");
        let parsed_evt = if raw_ts.is_empty() {
            None
        } else {
            chrono::DateTime::parse_from_rfc3339(&raw_ts)
                .map(|dt| dt.with_timezone(&chrono::Utc))
                .ok()
                .or_else(|| {
                    chrono::NaiveDateTime::parse_from_str(&raw_ts, "%Y-%m-%d %H:%M:%S%.f")
                        .or_else(|_| chrono::NaiveDateTime::parse_from_str(&raw_ts, "%Y-%m-%d %H:%M:%S"))
                        .ok()
                        .map(|ndt| chrono::DateTime::<chrono::Utc>::from_naive_utc_and_offset(ndt, chrono::Utc))
                })
        };

        records.push(CanonicalRecord {
            channel_id: channel,
            period,
            event_time_utc: parsed_evt,
            number: num,
            big_small,
            colors,
            import_id: None,
        });
    }

    Ok(IngestResult {
        records,
        issues,
        exact_duplicates,
        conflict_duplicates,
    })
}

pub fn ingest_csv_bytes(bytes: &[u8], default_channel_id: &str) -> Result<IngestResult, CoreError> {
    if bytes.len() > MAX_UPLOAD_BYTES {
        return Err(CoreError::LimitExceeded(format!(
            "upload byte size {} exceeds MAX_UPLOAD_BYTES ({})",
            bytes.len(),
            MAX_UPLOAD_BYTES
        )));
    }
    let mut rdr = csv::ReaderBuilder::new().flexible(true).from_reader(bytes);
    let headers: Vec<String> = rdr
        .headers()
        .map_err(|e| CoreError::Parse(e.to_string()))?
        .iter()
        .map(|s| s.to_string())
        .collect();
    let mut rows = Vec::new();
    for rec_res in rdr.records() {
        let rec = rec_res.map_err(|e| CoreError::Parse(e.to_string()))?;
        rows.push(rec.iter().map(|s| s.to_string()).collect());
        if rows.len() > MAX_UPLOAD_ROWS {
            return Err(CoreError::LimitExceeded("row limit exceeded".into()));
        }
    }
    normalize_rows(&headers, rows, default_channel_id)
}

pub fn ingest_xlsx_bytes(bytes: &[u8], default_channel_id: &str) -> Result<IngestResult, CoreError> {
    if bytes.len() > MAX_UPLOAD_BYTES {
        return Err(CoreError::LimitExceeded(format!(
            "upload byte size {} exceeds MAX_UPLOAD_BYTES ({})",
            bytes.len(),
            MAX_UPLOAD_BYTES
        )));
    }
    // Check declared uncompressed ZIP sizes (central directory headers PK\x01\x02) for zip-bomb defense (150 MB cap)
    if bytes.starts_with(b"PK") {
        let mut total_uncompressed: u64 = 0;
        let mut i = 0usize;
        while i + 46 <= bytes.len() {
            if &bytes[i..i + 4] == b"PK\x01\x02" {
                let uncomp = u32::from_le_bytes([bytes[i + 24], bytes[i + 25], bytes[i + 26], bytes[i + 27]]) as u64;
                total_uncompressed = total_uncompressed.saturating_add(uncomp);
                if total_uncompressed > 150 * 1024 * 1024 {
                    return Err(CoreError::LimitExceeded(
                        "XLSX uncompressed size exceeds 150 MB safety cap".into(),
                    ));
                }
                i += 46;
            } else {
                i += 1;
            }
        }
    }
    let cursor = Cursor::new(bytes);
    let mut wb =
        open_workbook_auto_from_rs(cursor).map_err(|e| CoreError::Parse(e.to_string()))?;
    let sheet_names = wb.sheet_names().to_vec();
    let first_sheet = sheet_names
        .first()
        .ok_or_else(|| CoreError::Parse("workbook has no sheets".into()))?;
    let range = wb
        .worksheet_range(first_sheet)
        .map_err(|e| CoreError::Parse(e.to_string()))?;
    let mut iter = range.rows();
    let Some(header_row) = iter.next() else {
        return Err(CoreError::Parse("empty worksheet".into()));
    };
    let cell_to_str = |c: &Data| match c {
        Data::Empty => String::new(),
        Data::String(s) => s.clone(),
        Data::Float(f) => f.to_string(),
        Data::Int(i) => i.to_string(),
        Data::Bool(b) => b.to_string(),
        other => other.to_string(),
    };
    let headers: Vec<String> = header_row.iter().map(cell_to_str).collect();
    let mut rows = Vec::new();
    for r in iter {
        rows.push(r.iter().map(cell_to_str).collect());
        if rows.len() > MAX_UPLOAD_ROWS {
            return Err(CoreError::LimitExceeded("row limit exceeded".into()));
        }
    }
    normalize_rows(&headers, rows, default_channel_id)
}
