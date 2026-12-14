use serde::Serialize;

use crate::ingest::sanitize_spreadsheet_cell;
use crate::types::CanonicalRecord;

pub fn export_normalized_csv(records: &[CanonicalRecord]) -> Vec<u8> {
    let mut wtr = csv::Writer::from_writer(Vec::new());
    let _ = wtr.write_record([
        "channel_id",
        "period",
        "event_time_utc",
        "number",
        "big_small",
        "colors",
    ]);
    for rec in records {
        let ts = rec
            .event_time_utc
            .map(|dt| dt.to_rfc3339())
            .unwrap_or_default();
        let _ = wtr.write_record([
            sanitize_spreadsheet_cell(&rec.channel_id),
            sanitize_spreadsheet_cell(&rec.period),
            sanitize_spreadsheet_cell(&ts),
            rec.number.to_string(),
            sanitize_spreadsheet_cell(&rec.big_small),
            sanitize_spreadsheet_cell(&rec.colors),
        ]);
    }
    wtr.into_inner().unwrap_or_default()
}

pub fn export_json_pretty<T: Serialize>(value: &T) -> Result<String, serde_json::Error> {
    serde_json::to_string_pretty(value)
}

pub fn escape_latex(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 8);
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str(r"\textbackslash{}"),
            '{' => out.push_str(r"\{"),
            '}' => out.push_str(r"\}"),
            '&' => out.push_str(r"\&"),
            '%' => out.push_str(r"\%"),
            '$' => out.push_str(r"\$"),
            '#' => out.push_str(r"\#"),
            '_' => out.push_str(r"\_"),
            '~' => out.push_str(r"\textasciitilde{}"),
            '^' => out.push_str(r"\textasciicircum{}"),
            _ => out.push(ch),
        }
    }
    out
}
