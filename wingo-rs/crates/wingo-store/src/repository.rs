use crate::connection::{scoped_connection, StoreError};
use crate::schema::{initialize_schema, table_exists};
use duckdb::{params, Connection};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::Path;
use uuid::Uuid;
use wingo_core::temporal::sort_key_for_period;
use wingo_core::types::CanonicalRecord;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UpsertSummary {
    pub inserted: usize,
    pub exact_duplicates: usize,
    pub conflicting_duplicates: usize,
    pub rows_excluded: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChannelInfo {
    pub channel_id: String,
    pub row_count: usize,
    pub min_period: String,
    pub max_period: String,
}

fn parse_duckdb_ts(raw: Option<&str>) -> Option<chrono::DateTime<chrono::Utc>> {
    let s = raw?.trim();
    chrono::NaiveDateTime::parse_from_str(s, "%Y-%m-%d %H:%M:%S%.f")
        .or_else(|_| chrono::NaiveDateTime::parse_from_str(s, "%Y-%m-%d %H:%M:%S"))
        .ok()
        .map(|ndt| chrono::DateTime::<chrono::Utc>::from_naive_utc_and_offset(ndt, chrono::Utc))
}

pub fn get_tx_seq(conn: &Connection) -> Result<i64, StoreError> {
    if !table_exists(conn, "dataset_meta")? {
        return Ok(0);
    }
    let val: Option<String> = conn
        .query_row(
            "SELECT value FROM dataset_meta WHERE key = 'tx_seq'",
            [],
            |r| r.get(0),
        )
        .ok();
    Ok(val.and_then(|s| s.parse::<i64>().ok()).unwrap_or(0))
}

fn bump_tx_seq(conn: &Connection) -> Result<i64, StoreError> {
    let next = get_tx_seq(conn)? + 1;
    if table_exists(conn, "dataset_meta")? {
        conn.execute(
            "INSERT OR REPLACE INTO dataset_meta (key, value) VALUES ('tx_seq', ?)",
            [next.to_string()],
        )?;
    }
    Ok(next)
}

struct RevisionRow {
    revision_id: String,
    channel_id: String,
    period: String,
    existing_number: i32,
    incoming_number: i32,
    existing_big_small: String,
    incoming_big_small: String,
    existing_colors: String,
    incoming_colors: String,
    existing_event_time_utc: Option<String>,
    incoming_event_time_utc: Option<String>,
    existing_import_id: String,
    incoming_import_id: String,
    conflict_type: String,
}

struct ExistingRecordRow {
    number: i32,
    big_small: Option<String>,
    colors: Option<String>,
    event_time_utc: Option<String>,
    import_id: String,
}

pub fn upsert_canonical_records(
    db_path: &Path,
    records: &[CanonicalRecord],
    source_type: &str,
    filename: Option<&str>,
) -> Result<UpsertSummary, StoreError> {
    let mut summary = UpsertSummary::default();
    if records.is_empty() {
        return Ok(summary);
    }

    let import_id = format!("imp_{}", &Uuid::new_v4().simple().to_string()[..12]);
    let mut hasher = Sha256::new();
    for r in records {
        hasher.update(r.channel_id.as_bytes());
        hasher.update(r.period.as_bytes());
        hasher.update([r.number]);
    }
    let payload_sha = hex::encode(hasher.finalize());

    scoped_connection(db_path, false, 8.0, |conn| {
        initialize_schema(conn)?;

        let mut seen: HashMap<(String, String), CanonicalRecord> = HashMap::new();
        let mut unique_records: Vec<CanonicalRecord> = Vec::new();
        let mut rev_rows: Vec<RevisionRow> = Vec::new();

        for rec in records {
            if rec.number > 9 || rec.period.trim().is_empty() {
                summary.rows_excluded += 1;
                continue;
            }
            let ch = if rec.channel_id.trim().is_empty() {
                "default".to_string()
            } else {
                rec.channel_id.trim().to_string()
            };
            let key = (ch.clone(), rec.period.trim().to_string());
            let evt_iso = rec.event_time_utc.map(|dt| dt.format("%Y-%m-%d %H:%M:%S%.6f").to_string());

            if let Some(ex) = seen.get(&key) {
                let ex_evt = ex.event_time_utc.map(|dt| dt.format("%Y-%m-%d %H:%M:%S%.6f").to_string());
                let differs = ex.number != rec.number
                    || ex.big_small != rec.big_small
                    || ex.colors != rec.colors
                    || ex_evt != evt_iso;
                let ctype = if differs {
                    summary.conflicting_duplicates += 1;
                    "intra_batch_value_conflict"
                } else {
                    summary.exact_duplicates += 1;
                    "intra_batch_exact_duplicate"
                };
                rev_rows.push(RevisionRow {
                    revision_id: format!("{import_id}_{}", &Uuid::new_v4().simple().to_string()[..12]),
                    channel_id: ch,
                    period: key.1,
                    existing_number: i32::from(ex.number),
                    incoming_number: i32::from(rec.number),
                    existing_big_small: ex.big_small.clone(),
                    incoming_big_small: rec.big_small.clone(),
                    existing_colors: ex.colors.clone(),
                    incoming_colors: rec.colors.clone(),
                    existing_event_time_utc: ex_evt,
                    incoming_event_time_utc: evt_iso,
                    existing_import_id: ex.import_id.clone().unwrap_or_else(|| import_id.clone()),
                    incoming_import_id: rec.import_id.clone().unwrap_or_else(|| import_id.clone()),
                    conflict_type: ctype.to_string(),
                });
                continue;
            }
            let mut normalized = rec.clone();
            normalized.channel_id = ch;
            normalized.period = key.1.clone();
            if normalized.import_id.is_none() {
                normalized.import_id = Some(import_id.clone());
            }
            seen.insert(key, normalized.clone());
            unique_records.push(normalized);
        }

        conn.execute_batch("BEGIN TRANSACTION;")?;
        let tx_res: Result<(), StoreError> = (|| {
            for rec in &unique_records {
                let evt_str = rec
                    .event_time_utc
                    .map(|dt| dt.format("%Y-%m-%d %H:%M:%S%.6f").to_string());
                let imp = rec.import_id.as_deref().unwrap_or(&import_id);

                let existing: Option<ExistingRecordRow> = match conn.query_row(
                    "SELECT number, big_small, colors, CAST(event_time_utc AS VARCHAR), import_id
                     FROM records WHERE channel_id = ? AND period = ?",
                    params![&rec.channel_id, &rec.period],
                    |r| {
                        Ok(ExistingRecordRow {
                            number: r.get(0)?,
                            big_small: r.get(1)?,
                            colors: r.get(2)?,
                            event_time_utc: r.get(3)?,
                            import_id: r.get(4)?,
                        })
                    },
                ) {
                    Ok(row) => Some(row),
                    Err(duckdb::Error::QueryReturnedNoRows) => None,
                    Err(e) => return Err(StoreError::DuckDb(e)),
                };

                if let Some(ex_row) = existing {
                    let ex_dt = parse_duckdb_ts(ex_row.event_time_utc.as_deref());
                    let differs = ex_row.number != i32::from(rec.number)
                        || ex_row.big_small.as_deref().unwrap_or("") != rec.big_small
                        || ex_row.colors.as_deref().unwrap_or("") != rec.colors
                        || ex_dt != rec.event_time_utc;
                    let ctype = if differs {
                        summary.conflicting_duplicates += 1;
                        "value_conflict"
                    } else {
                        summary.exact_duplicates += 1;
                        "exact_duplicate"
                    };
                    rev_rows.push(RevisionRow {
                        revision_id: format!(
                            "{import_id}_{}",
                            &Uuid::new_v4().simple().to_string()[..12]
                        ),
                        channel_id: rec.channel_id.clone(),
                        period: rec.period.clone(),
                        existing_number: ex_row.number,
                        incoming_number: i32::from(rec.number),
                        existing_big_small: ex_row.big_small.unwrap_or_default(),
                        incoming_big_small: rec.big_small.clone(),
                        existing_colors: ex_row.colors.unwrap_or_default(),
                        incoming_colors: rec.colors.clone(),
                        existing_event_time_utc: ex_row.event_time_utc,
                        incoming_event_time_utc: evt_str,
                        existing_import_id: ex_row.import_id,
                        incoming_import_id: imp.to_string(),
                        conflict_type: ctype.to_string(),
                    });
                } else {
                    conn.execute(
                        "INSERT INTO records (channel_id, period, event_time_utc, number, big_small, colors, import_id)
                         VALUES (?, ?, TRY_CAST(? AS TIMESTAMP), ?, ?, ?, ?)",
                        params![
                            &rec.channel_id,
                            &rec.period,
                            evt_str,
                            i32::from(rec.number),
                            &rec.big_small,
                            &rec.colors,
                            imp
                        ],
                    )?;
                    summary.inserted += 1;
                }
            }

            for rev in &rev_rows {
                conn.execute(
                    "INSERT INTO record_revisions (
                        revision_id, channel_id, period, existing_number, incoming_number,
                        existing_big_small, incoming_big_small, existing_colors, incoming_colors,
                        existing_event_time_utc, incoming_event_time_utc,
                        existing_import_id, incoming_import_id, conflict_type
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, TRY_CAST(? AS TIMESTAMP), TRY_CAST(? AS TIMESTAMP), ?, ?, ?)",
                    params![
                        &rev.revision_id,
                        &rev.channel_id,
                        &rev.period,
                        &rev.existing_number,
                        &rev.incoming_number,
                        &rev.existing_big_small,
                        &rev.incoming_big_small,
                        &rev.existing_colors,
                        &rev.incoming_colors,
                        &rev.existing_event_time_utc,
                        &rev.incoming_event_time_utc,
                        &rev.existing_import_id,
                        &rev.incoming_import_id,
                        &rev.conflict_type
                    ],
                )?;
            }

            let primary_ch = unique_records
                .first()
                .map(|r| r.channel_id.as_str())
                .unwrap_or("default");
            conn.execute(
                "INSERT OR IGNORE INTO import_batches (
                    import_id, channel_id, filename, rows_total, rows_valid, rows_excluded, source_type, payload_sha256
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                params![
                    &import_id,
                    primary_ch,
                    filename.unwrap_or(""),
                    records.len() as i64,
                    unique_records.len() as i64,
                    summary.rows_excluded as i64,
                    source_type,
                    &payload_sha
                ],
            )?;

            if summary.inserted > 0 || summary.conflicting_duplicates > 0 {
                bump_tx_seq(conn)?;
            }
            Ok(())
        })();

        match tx_res {
            Ok(()) => {
                conn.execute_batch("COMMIT;")?;
                Ok(summary)
            }
            Err(err) => {
                let _ = conn.execute_batch("ROLLBACK;");
                Err(err)
            }
        }
    })
}

pub fn load_records(
    db_path: &Path,
    channel_id: Option<&str>,
    limit: Option<usize>,
) -> Result<Vec<CanonicalRecord>, StoreError> {
    if !db_path.exists() && db_path != Path::new(":memory:") {
        return Ok(Vec::new());
    }
    scoped_connection(db_path, true, 5.0, |conn| {
        if !table_exists(conn, "records")? {
            return Ok(Vec::new());
        }

        let base_sql = if channel_id.is_some() {
            "SELECT channel_id, period, CAST(event_time_utc AS VARCHAR), number, big_small, colors, import_id
             FROM records WHERE channel_id = ?"
        } else {
            let has_live: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM records WHERE channel_id = 'wingo_30s'",
                    [],
                    |r| r.get(0),
                )
                .unwrap_or(0);
            if has_live > 0 {
                "SELECT channel_id, period, CAST(event_time_utc AS VARCHAR), number, big_small, colors, import_id
                 FROM records
                 WHERE channel_id = 'wingo_30s'
                    OR (channel_id NOT IN ('synthetic_rng', 'simulation_fallback')
                        AND period NOT LIKE 'SYNTH%'
                        AND period NOT LIKE 'SIM-%')"
            } else {
                "SELECT channel_id, period, CAST(event_time_utc AS VARCHAR), number, big_small, colors, import_id
                 FROM records"
            }
        };
        let owned_sql;
        let sql = if let Some(lim) = limit {
            owned_sql = format!(
                "{base_sql} ORDER BY LENGTH(period) DESC, period DESC LIMIT {}",
                lim.max(1)
            );
            owned_sql.as_str()
        } else {
            base_sql
        };

        let mut stmt = conn.prepare(sql)?;
        let mut records = Vec::new();
        let map_row = |r: &duckdb::Row| -> duckdb::Result<CanonicalRecord> {
            let num: i32 = r.get(3)?;
            let evt_s: Option<String> = r.get(2)?;
            let evt = evt_s.and_then(|s| {
                chrono::NaiveDateTime::parse_from_str(&s, "%Y-%m-%d %H:%M:%S%.f")
                    .or_else(|_| chrono::NaiveDateTime::parse_from_str(&s, "%Y-%m-%d %H:%M:%S"))
                    .ok()
                    .map(|ndt| chrono::DateTime::<chrono::Utc>::from_naive_utc_and_offset(ndt, chrono::Utc))
            });
            let number = num.clamp(0, 9) as u8;
            let big_small: Option<String> = r.get(4)?;
            let colors: Option<String> = r.get(5)?;
            Ok(CanonicalRecord {
                channel_id: r.get(0)?,
                period: r.get(1)?,
                event_time_utc: evt,
                number,
                big_small: big_small.unwrap_or_else(|| if number >= 5 { "Big" } else { "Small" }.into()),
                colors: colors.unwrap_or_default(),
                import_id: r.get(6)?,
            })
        };

        if let Some(ch) = channel_id {
            let rows = stmt.query_map([ch], map_row)?;
            for item in rows {
                records.push(item?);
            }
        } else {
            let rows = stmt.query_map([], map_row)?;
            for item in rows {
                records.push(item?);
            }
        }

        if channel_id.is_some() {
            records.sort_by_key(|r| (r.channel_id.clone(), sort_key_for_period(&r.period)));
        } else {
            records.sort_by_key(|r| (sort_key_for_period(&r.period), r.channel_id.clone()));
        }
        if let Some(lim) = limit
            && records.len() > lim
        {
            records = records.split_off(records.len() - lim);
        }
        Ok(records)
    })
}

pub fn list_channels(db_path: &Path) -> Result<Vec<ChannelInfo>, StoreError> {
    if !db_path.exists() && db_path != Path::new(":memory:") {
        return Ok(Vec::new());
    }
    scoped_connection(db_path, true, 5.0, |conn| {
        if !table_exists(conn, "records")? {
            return Ok(Vec::new());
        }
        let mut stmt = conn.prepare(
            "SELECT channel_id, COUNT(*), MIN(period), MAX(period)
             FROM records GROUP BY channel_id ORDER BY COUNT(*) DESC, channel_id ASC",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok(ChannelInfo {
                channel_id: r.get(0)?,
                row_count: r.get::<_, i64>(1)?.max(0) as usize,
                min_period: r.get(2)?,
                max_period: r.get(3)?,
            })
        })?;
        let mut out = Vec::new();
        for item in rows {
            out.push(item?);
        }
        Ok(out)
    })
}
