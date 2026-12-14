use crate::connection::{scoped_connection, StoreError};
use crate::schema::{initialize_schema, table_exists};
use duckdb::params;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::PathBuf;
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
