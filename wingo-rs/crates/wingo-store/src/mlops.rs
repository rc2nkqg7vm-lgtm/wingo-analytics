use crate::connection::{scoped_connection, StoreError};
use crate::schema::{initialize_schema, table_exists};
use duckdb::params;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelRecord {
    pub model_id: String,
    pub family: String,
    pub architecture: String,
    pub version: String,
    pub is_champion: bool,
    pub stage: String,
    pub metrics: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromotionVerdict {
    pub promote: bool,
    pub reason: String,
    pub brier_delta: Option<f64>,
}

pub struct ModelRegistry {
    pub db_path: PathBuf,
}

impl ModelRegistry {
    pub fn new(db_path: PathBuf) -> Self {
        Self { db_path }
    }

    pub fn register_model(
        &self,
        family: &str,
        architecture: &str,
        version: &str,
        metrics: Value,
        is_champion: bool,
    ) -> Result<String, StoreError> {
        let model_id = format!("mdl_{family}_{}", &Uuid::new_v4().simple().to_string()[..10]);
        let metrics_json = serde_json::to_string(&metrics).unwrap_or_else(|_| "{}".into());
        let stage = if is_champion { "champion" } else { "candidate" };

        scoped_connection(&self.db_path, false, 8.0, |conn| {
            initialize_schema(conn)?;
            if is_champion {
                conn.execute(
                    "UPDATE model_registry SET is_champion = FALSE, stage = 'archived'
                     WHERE family = ? AND (is_champion = TRUE OR stage = 'champion')",
                    [family],
                )?;
            }
            conn.execute(
                "INSERT INTO model_registry (
                    model_id, family, architecture, version, is_champion, stage, metrics_json
                 ) VALUES (?, ?, ?, ?, ?, ?, ?)",
                params![
                    &model_id,
                    family,
                    architecture,
                    version,
                    is_champion,
                    stage,
                    &metrics_json
                ],
            )?;
            Ok(())
        })?;
        Ok(model_id)
    }

    pub fn list_models(&self, family: Option<&str>) -> Result<Vec<ModelRecord>, StoreError> {
        if !self.db_path.exists() {
            return Ok(Vec::new());
        }
        scoped_connection(&self.db_path, true, 5.0, |conn| {
            if !table_exists(conn, "model_registry")? {
                return Ok(Vec::new());
            }
            let sql = if family.is_some() {
                "SELECT model_id, family, architecture, version, is_champion, stage, metrics_json
                 FROM model_registry WHERE family = ? ORDER BY created_at DESC"
            } else {
                "SELECT model_id, family, architecture, version, is_champion, stage, metrics_json
                 FROM model_registry ORDER BY created_at DESC"
            };
            let mut stmt = conn.prepare(sql)?;
            let mut out = Vec::new();
            let map_row = |r: &duckdb::Row| -> duckdb::Result<ModelRecord> {
                let mj: Option<String> = r.get(6)?;
                let metrics = mj
                    .and_then(|s| serde_json::from_str::<Value>(&s).ok())
                    .unwrap_or(Value::Null);
                Ok(ModelRecord {
                    model_id: r.get(0)?,
                    family: r.get(1)?,
                    architecture: r.get(2)?,
                    version: r.get(3)?,
                    is_champion: r.get(4)?,
                    stage: r.get(5)?,
                    metrics,
                })
            };
            if let Some(fam) = family {
                for item in stmt.query_map([fam], map_row)? {
                    out.push(item?);
                }
            } else {
                for item in stmt.query_map([], map_row)? {
                    out.push(item?);
                }
            }
            Ok(out)
        })
    }
}

pub struct ChampionChallengerManager;

impl ChampionChallengerManager {
    pub fn evaluate_challenger(
        champion_brier: Option<f64>,
        champion_ece: Option<f64>,
        challenger_brier: f64,
        challenger_ece: f64,
        eval_n: usize,
        passed_gate: bool,
    ) -> PromotionVerdict {
        let min_eval_n = 30usize;
        let min_brier_improvement = 0.002f64;

        if !passed_gate || eval_n < min_eval_n || challenger_ece > 0.15 {
            return PromotionVerdict {
                promote: false,
                reason: "Challenger failed validation gate (ECE/N/status gate)".into(),
                brier_delta: None,
            };
        }
        let Some(brier_champ) = champion_brier else {
            return PromotionVerdict {
                promote: true,
                reason: "No prior Champion exists; validated Challenger qualifies as initial Champion.".into(),
                brier_delta: None,
            };
        };
        let ece_champ = champion_ece.unwrap_or(1.0);
        let delta_brier = brier_champ - challenger_brier;
        let rounded_delta = (delta_brier * 100_000.0).round() / 100_000.0;
        if delta_brier >= min_brier_improvement && challenger_ece <= ece_champ + 0.02 {
            PromotionVerdict {
                promote: true,
                reason: format!(
                    "Challenger reduced Brier by {delta_brier:.4} while keeping ECE={challenger_ece:.4}<=champ+0.02"
                ),
                brier_delta: Some(rounded_delta),
            }
        } else {
            PromotionVerdict {
                promote: false,
                reason: format!(
                    "Challenger Brier improvement {delta_brier:.4} below {min_brier_improvement:.4} threshold or ECE degraded ({challenger_ece:.4} vs {ece_champ:.4})."
                ),
                brier_delta: Some(rounded_delta),
            }
        }
    }
}

pub fn list_evaluations(
    db_path: &Path,
    model_family: Option<&str>,
    channel_id: Option<&str>,
    limit: usize,
) -> Result<Vec<Value>, StoreError> {
    if !db_path.exists() {
        return Ok(Vec::new());
    }
    let lim = limit.clamp(1, 500) as i64;
    let fam = model_family.map(str::trim).filter(|s| !s.is_empty());
    let chan = channel_id.map(str::trim).filter(|s| !s.is_empty());

    scoped_connection(db_path, true, 5.0, |conn| {
        if !table_exists(conn, "evaluation_ledger")? {
            return Ok(Vec::new());
        }
        let mut clauses: Vec<&'static str> = Vec::new();
        let mut params_vec: Vec<duckdb::types::Value> = Vec::new();
        if let Some(f) = fam {
            clauses.push("model_family = ?");
            params_vec.push(duckdb::types::Value::Text(f.to_string()));
        }
        if let Some(c) = chan {
            clauses.push("channel_id = ?");
            params_vec.push(duckdb::types::Value::Text(c.to_string()));
        }
        params_vec.push(duckdb::types::Value::BigInt(lim));
        let where_sql = if clauses.is_empty() {
            String::new()
        } else {
            format!(" WHERE {}", clauses.join(" AND "))
        };
        let sql = format!(
            "SELECT eval_id, model_id, model_family, dataset_hash, channel_id,
                    split_start_period, split_end_period, train_n, eval_n,
                    accuracy, precision_val, recall_val, f1_val,
                    brier_score, log_loss_val, ece, ci_low, ci_high,
                    n_eff, passed_gate, gate_reason, device_executed,
                    calibration_method, CAST(created_at AS VARCHAR)
             FROM evaluation_ledger{where_sql} ORDER BY created_at DESC LIMIT ?"
        );
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(duckdb::params_from_iter(params_vec.iter()), |r| {
            Ok(json!({
                "eval_id": r.get::<_, String>(0)?,
                "model_id": r.get::<_, Option<String>>(1)?,
                "model_family": r.get::<_, String>(2)?,
                "dataset_hash": r.get::<_, Option<String>>(3)?,
                "channel_id": r.get::<_, String>(4)?,
                "split_start_period": r.get::<_, Option<String>>(5)?,
                "split_end_period": r.get::<_, Option<String>>(6)?,
                "train_n": r.get::<_, Option<i64>>(7)?,
                "eval_n": r.get::<_, Option<i64>>(8)?,
                "accuracy": r.get::<_, Option<f64>>(9)?,
                "precision_val": r.get::<_, Option<f64>>(10)?,
                "recall_val": r.get::<_, Option<f64>>(11)?,
                "f1_val": r.get::<_, Option<f64>>(12)?,
                "brier_score": r.get::<_, Option<f64>>(13)?,
                "log_loss_val": r.get::<_, Option<f64>>(14)?,
                "ece": r.get::<_, Option<f64>>(15)?,
                "ci_low": r.get::<_, Option<f64>>(16)?,
                "ci_high": r.get::<_, Option<f64>>(17)?,
                "n_eff": r.get::<_, Option<f64>>(18)?,
                "passed_gate": r.get::<_, Option<bool>>(19)?,
                "gate_reason": r.get::<_, Option<String>>(20)?,
                "device_executed": r.get::<_, String>(21)?,
                "calibration_method": r.get::<_, Option<String>>(22)?,
                "created_at": r.get::<_, Option<String>>(23)?,
            }))
        })?;
        let mut out = Vec::new();
        for item in rows {
            out.push(item?);
        }
        Ok(out)
    })
}

pub fn list_experiments(
    db_path: &Path,
    study_name: Option<&str>,
    limit: usize,
) -> Result<Vec<Value>, StoreError> {
    if !db_path.exists() {
        return Ok(Vec::new());
    }
    let lim = limit.clamp(1, 500) as i64;
    let study = study_name.map(str::trim).filter(|s| !s.is_empty());

    scoped_connection(db_path, true, 5.0, |conn| {
        if !table_exists(conn, "experiments")? {
            return Ok(Vec::new());
        }
        let mut params_vec: Vec<duckdb::types::Value> = Vec::new();
        let where_sql = if let Some(s) = study {
            params_vec.push(duckdb::types::Value::Text(s.to_string()));
            " WHERE study_name = ?"
        } else {
            ""
        };
        params_vec.push(duckdb::types::Value::BigInt(lim));
        let sql = format!(
            "SELECT experiment_id, study_name, model_family, search_method, dataset_hash,
                    trial_number, hyperparameters_json, objective_name, objective_value,
                    metrics_json, device_executed, duration_ms, status, CAST(created_at AS VARCHAR)
             FROM experiments{where_sql} ORDER BY created_at DESC LIMIT ?"
        );
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(duckdb::params_from_iter(params_vec.iter()), |r| {
            let hp_raw: Option<String> = r.get(6)?;
            let metrics_raw: Option<String> = r.get(9)?;
            Ok(json!({
                "experiment_id": r.get::<_, String>(0)?,
                "study_name": r.get::<_, String>(1)?,
                "model_family": r.get::<_, String>(2)?,
                "search_method": r.get::<_, String>(3)?,
                "dataset_hash": r.get::<_, Option<String>>(4)?,
                "trial_number": r.get::<_, i64>(5)?,
                "hyperparameters_json": hp_raw,
                "hyperparameters": hp_raw.as_deref().and_then(|s| serde_json::from_str::<Value>(s).ok()),
                "objective_name": r.get::<_, String>(7)?,
                "objective_value": r.get::<_, Option<f64>>(8)?,
                "metrics_json": metrics_raw,
                "metrics": metrics_raw.as_deref().and_then(|s| serde_json::from_str::<Value>(s).ok()),
                "device_executed": r.get::<_, String>(10)?,
                "duration_ms": r.get::<_, Option<f64>>(11)?,
                "status": r.get::<_, String>(12)?,
                "created_at": r.get::<_, Option<String>>(13)?,
            }))
        })?;
        let mut out = Vec::new();
        for item in rows {
            out.push(item?);
        }
        Ok(out)
    })
}

pub fn list_alerts(
    db_path: &Path,
    unacknowledged_only: bool,
    limit: usize,
) -> Result<Vec<Value>, StoreError> {
    if !db_path.exists() {
        return Ok(Vec::new());
    }
    let lim = limit.clamp(1, 500) as i64;
    let where_sql = if unacknowledged_only {
        " WHERE acknowledged = FALSE"
    } else {
        ""
    };
    scoped_connection(db_path, true, 5.0, |conn| {
        if !table_exists(conn, "alert_history")? {
            return Ok(Vec::new());
        }
        let sql = format!(
            "SELECT alert_id, severity, category, title, message, dedup_key,
                    escalation_level, acknowledged, acknowledged_by,
                    CAST(created_at AS VARCHAR), CAST(acknowledged_at AS VARCHAR)
             FROM alert_history{where_sql} ORDER BY created_at DESC LIMIT ?"
        );
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map([lim], |r| {
            Ok(json!({
                "alert_id": r.get::<_, String>(0)?,
                "severity": r.get::<_, String>(1)?,
                "category": r.get::<_, String>(2)?,
                "title": r.get::<_, String>(3)?,
                "message": r.get::<_, String>(4)?,
                "dedup_key": r.get::<_, String>(5)?,
                "escalation_level": r.get::<_, Option<i64>>(6)?.unwrap_or(1),
                "acknowledged": r.get::<_, Option<bool>>(7)?.unwrap_or(false),
                "acknowledged_by": r.get::<_, Option<String>>(8)?,
                "created_at": r.get::<_, Option<String>>(9)?,
                "acknowledged_at": r.get::<_, Option<String>>(10)?,
            }))
        })?;
        let mut out = Vec::new();
        for item in rows {
            out.push(item?);
        }
        Ok(out)
    })
}

pub fn acknowledge_alert(
    db_path: &Path,
    alert_id: &str,
    actor: &str,
) -> Result<bool, StoreError> {
    if !db_path.exists() {
        return Ok(false);
    }
    scoped_connection(db_path, false, 5.0, |conn| {
        if !table_exists(conn, "alert_history")? {
            return Ok(false);
        }
        let exists: i64 = conn.query_row(
            "SELECT COUNT(*) FROM alert_history WHERE alert_id = ?",
            [alert_id],
            |r| r.get(0),
        )?;
        if exists == 0 {
            return Ok(false);
        }
        conn.execute(
            "UPDATE alert_history SET acknowledged = TRUE, acknowledged_by = ?, acknowledged_at = current_timestamp WHERE alert_id = ?",
            [actor, alert_id],
        )?;
        Ok(true)
    })
}
