use crate::connection::{scoped_connection, StoreError};
use crate::schema::{initialize_schema, table_exists};
use duckdb::params;
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::PathBuf;
use uuid::Uuid;
use wingo_core::security::validate_external_url;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParameterSpec {
    pub group: String,
    pub key: String,
    pub default: Value,
    pub value_type: String,
    pub min_val: Option<f64>,
    pub max_val: Option<f64>,
    pub choices: Vec<String>,
    pub requires_retrain: bool,
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParameterChange {
    pub change_id: String,
    pub group: String,
    pub key: String,
    pub old_value: Value,
    pub new_value: Value,
    pub requires_retrain: bool,
    pub actor: String,
    pub reason: String,
}

pub fn parameter_specs() -> Vec<ParameterSpec> {
    vec![
        ParameterSpec {
            group: "ingestion".into(),
            key: "poll_interval_s".into(),
            default: json!(30.0),
            value_type: "float".into(),
            min_val: Some(1.0),
            max_val: Some(3600.0),
            choices: vec![],
            requires_retrain: false,
            description: "Primary API polling cadence (seconds)".into(),
        },
        ParameterSpec {
            group: "ingestion".into(),
            key: "queue_max_items".into(),
            default: json!(10000),
            value_type: "int".into(),
            min_val: Some(100.0),
            max_val: Some(500000.0),
            choices: vec![],
            requires_retrain: false,
            description: "Persistent ingestion queue capacity".into(),
        },
        ParameterSpec {
            group: "ingestion".into(),
            key: "overflow_policy".into(),
            default: json!("drop_oldest"),
            value_type: "str".into(),
            min_val: None,
            max_val: None,
            choices: vec!["drop_oldest".into(), "reject_new".into()],
            requires_retrain: false,
            description: "Bounded queue backpressure policy".into(),
        },
        ParameterSpec {
            group: "time_service".into(),
            key: "drift_alert_ms".into(),
            default: json!(5000.0),
            value_type: "float".into(),
            min_val: Some(250.0),
            max_val: Some(60000.0),
            choices: vec![],
            requires_retrain: false,
            description: "Server vs UTC clock drift alert threshold (ms)".into(),
        },
        ParameterSpec {
            group: "compute".into(),
            key: "prefer_gpu".into(),
            default: json!(true),
            value_type: "bool".into(),
            min_val: None,
            max_val: None,
            choices: vec![],
            requires_retrain: false,
            description: "Prefer RTX CUDA execution when available".into(),
        },
        ParameterSpec {
            group: "compute".into(),
            key: "max_vram_fraction".into(),
            default: json!(0.78),
            value_type: "float".into(),
            min_val: Some(0.25),
            max_val: Some(0.95),
            choices: vec![],
            requires_retrain: false,
            description: "Maximum GPU VRAM allocation fraction".into(),
        },
        ParameterSpec {
            group: "mlops".into(),
            key: "calibration_method".into(),
            default: json!("temperature"),
            value_type: "str".into(),
            min_val: None,
            max_val: None,
            choices: vec!["temperature".into(), "platt".into(), "isotonic".into(), "none".into()],
            requires_retrain: true,
            description: "OOF probability calibration strategy".into(),
        },
        ParameterSpec {
            group: "mlops".into(),
            key: "purge_gap".into(),
            default: json!(5),
            value_type: "int".into(),
            min_val: Some(1.0),
            max_val: Some(50.0),
            choices: vec![],
            requires_retrain: true,
            description: "Chronological CV purge gap between train/cal/eval".into(),
        },
        ParameterSpec {
            group: "mlops".into(),
            key: "drift_psi_threshold".into(),
            default: json!(0.20),
            value_type: "float".into(),
            min_val: Some(0.05),
            max_val: Some(1.0),
            choices: vec![],
            requires_retrain: false,
            description: "Population Stability Index drift trigger".into(),
        },
        ParameterSpec {
            group: "mlops".into(),
            key: "retrain_cooldown_s".into(),
            default: json!(600.0),
            value_type: "float".into(),
            min_val: Some(30.0),
            max_val: Some(86400.0),
            choices: vec![],
            requires_retrain: false,
            description: "Minimum cooldown between drift-triggered retrains".into(),
        },
        ParameterSpec {
            group: "mlops".into(),
            key: "hpo_max_trials".into(),
            default: json!(6),
            value_type: "int".into(),
            min_val: Some(1.0),
            max_val: Some(32.0),
            choices: vec![],
            requires_retrain: false,
            description: "Maximum HPO trials per laptop run".into(),
        },
        ParameterSpec {
            group: "mlops".into(),
            key: "gpu_mode".into(),
            default: json!("default"),
            value_type: "str".into(),
            min_val: None,
            max_val: None,
            choices: vec!["default".into(), "pro".into(), "high_performance".into()],
            requires_retrain: true,
            description: "RTX GPU compute tier: default / pro / high_performance".into(),
        },
        ParameterSpec {
            group: "mlops".into(),
            key: "auto_train_live".into(),
            default: json!(true),
            value_type: "bool".into(),
            min_val: None,
            max_val: None,
            choices: vec![],
            requires_retrain: false,
            description: "Continuously retrain GPU ensemble on new live WinGo draws".into(),
        },
        ParameterSpec {
            group: "mlops".into(),
            key: "markov_max_order".into(),
            default: json!(5),
            value_type: "int".into(),
            min_val: Some(1.0),
            max_val: Some(7.0),
            choices: vec![],
            requires_retrain: true,
            description: "Maximum Markov Chain context order (lags 1..K)".into(),
        },
        ParameterSpec {
            group: "mlops".into(),
            key: "markov_alpha".into(),
            default: json!(1.25),
            value_type: "float".into(),
            min_val: Some(0.05),
            max_val: Some(25.0),
            choices: vec![],
            requires_retrain: true,
            description: "Multi-parameter Markov Dirichlet smoothing prior (alpha)".into(),
        },
        ParameterSpec {
            group: "mlops".into(),
            key: "markov_decay_halflife".into(),
            default: json!(600),
            value_type: "int".into(),
            min_val: Some(50.0),
            max_val: Some(20000.0),
            choices: vec![],
            requires_retrain: true,
            description: "Recency exponential decay half-life in draws".into(),
        },
        ParameterSpec {
            group: "mlops".into(),
            key: "markov_temperature".into(),
            default: json!(1.0),
            value_type: "float".into(),
            min_val: Some(0.3),
            max_val: Some(4.0),
            choices: vec![],
            requires_retrain: true,
            description: "Markov probability calibration softmax temperature".into(),
        },
        ParameterSpec {
            group: "operations".into(),
            key: "alert_cooldown_s".into(),
            default: json!(120.0),
            value_type: "float".into(),
            min_val: Some(5.0),
            max_val: Some(3600.0),
            choices: vec![],
            requires_retrain: false,
            description: "Notification deduplication cooldown (seconds)".into(),
        },
        ParameterSpec {
            group: "operations".into(),
            key: "auth_required".into(),
            default: json!(false),
            value_type: "bool".into(),
            min_val: None,
            max_val: None,
            choices: vec![],
            requires_retrain: false,
            description: "Require RBAC credentials on control actions".into(),
        },
        ParameterSpec {
            group: "operations".into(),
            key: "target_website".into(),
            default: json!("https://yaarwin1.com/#/saasLottery/WinGo?gameCode=WinGo_30S&lottery=WinGo"),
            value_type: "str".into(),
            min_val: None,
            max_val: None,
            choices: vec![],
            requires_retrain: false,
            description: "Primary live WinGo website URL".into(),
        },
        ParameterSpec {
            group: "operations".into(),
            key: "api_endpoint_url".into(),
            default: json!("https://api.yaarwapi62in.com/api/webapi"),
            value_type: "str".into(),
            min_val: None,
            max_val: None,
            choices: vec![],
            requires_retrain: false,
            description: "Primary live WinGo upstream REST API endpoint".into(),
        },
        ParameterSpec {
            group: "operations".into(),
            key: "custom_api_key_header".into(),
            default: json!("X-API-Key"),
            value_type: "str".into(),
            min_val: None,
            max_val: None,
            choices: vec![],
            requires_retrain: false,
            description: "Header name for optional external API key auth".into(),
        },
    ]
}

pub struct ParameterManager {
    pub db_path: PathBuf,
    specs: BTreeMap<(String, String), ParameterSpec>,
    values: RwLock<BTreeMap<(String, String), Value>>,
    last_db_sig: parking_lot::Mutex<Option<(std::time::SystemTime, u64)>>,
}

impl ParameterManager {
    pub fn new(db_path: PathBuf) -> Self {
        let mut specs = BTreeMap::new();
        let mut defaults = BTreeMap::new();
        for spec in parameter_specs() {
            let k = (spec.group.clone(), spec.key.clone());
            defaults.insert(k.clone(), spec.default.clone());
            specs.insert(k, spec);
        }
        let mgr = Self {
            db_path,
            specs,
            values: RwLock::new(defaults),
            last_db_sig: parking_lot::Mutex::new(None),
        };
        mgr.load_latest_from_db();
        mgr
    }

    pub fn load_latest_from_db(&self) {
        if !self.db_path.exists() {
            return;
        }
        let sig = std::fs::metadata(&self.db_path)
            .ok()
            .and_then(|m| m.modified().ok().map(|t| (t, m.len())));
        {
            let guard = self.last_db_sig.lock();
            if sig.is_some() && *guard == sig {
                return;
            }
        }
        let Ok(rows) = scoped_connection(&self.db_path, true, 3.0, |conn| {
            if !table_exists(conn, "parameter_history")? {
                return Ok(Vec::new());
            }
            let mut stmt = conn.prepare(
                "SELECT param_group, param_key, new_value_json
                 FROM parameter_history ORDER BY changed_at ASC",
            )?;
            let mapped = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                ))
            })?;
            let mut out = Vec::new();
            for item in mapped {
                out.push(item?);
            }
            Ok(out)
        }) else {
            return;
        };

        let mut guard = self.values.write();
        for (g, k, val_json) in rows {
            let key = (g, k);
            if self.specs.contains_key(&key)
                && let Ok(parsed) = serde_json::from_str::<Value>(&val_json)
            {
                guard.insert(key, parsed);
            }
        }
        *self.last_db_sig.lock() = sig;
    }

    fn validate_value(&self, spec: &ParameterSpec, raw: &Value) -> Result<Value, StoreError> {
        match spec.value_type.as_str() {
            "bool" => {
                let b = match raw {
                    Value::Bool(b) => *b,
                    Value::String(s) => {
                        matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on")
                    }
                    Value::Number(n) => n.as_i64().map(|v| v != 0).unwrap_or(false),
                    _ => return Err(StoreError::Validation("invalid boolean".into())),
                };
                Ok(Value::Bool(b))
            }
            "int" => {
                let iv = match raw {
                    Value::Number(n) => n
                        .as_i64()
                        .or_else(|| n.as_f64().map(|f| f as i64))
                        .ok_or_else(|| StoreError::Validation("invalid int".into()))?,
                    Value::String(s) => s
                        .trim()
                        .parse::<i64>()
                        .map_err(|_| StoreError::Validation("invalid int string".into()))?,
                    _ => return Err(StoreError::Validation("invalid int".into())),
                };
                if let Some(min_v) = spec.min_val
                    && iv < min_v as i64
                {
                    return Err(StoreError::Validation(format!(
                        "{}.{} must be >= {}",
                        spec.group, spec.key, min_v as i64
                    )));
                }
                if let Some(max_v) = spec.max_val
                    && iv > max_v as i64
                {
                    return Err(StoreError::Validation(format!(
                        "{}.{} must be <= {}",
                        spec.group, spec.key, max_v as i64
                    )));
                }
                Ok(json!(iv))
            }
            "float" => {
                let fv = match raw {
                    Value::Number(n) => n
                        .as_f64()
                        .ok_or_else(|| StoreError::Validation("invalid float".into()))?,
                    Value::String(s) => s
                        .trim()
                        .parse::<f64>()
                        .map_err(|_| StoreError::Validation("invalid float string".into()))?,
                    _ => return Err(StoreError::Validation("invalid float".into())),
                };
                if !fv.is_finite() {
                    return Err(StoreError::Validation(format!(
                        "{}.{} must be finite",
                        spec.group, spec.key
                    )));
                }
                if let Some(min_v) = spec.min_val
                    && fv < min_v
                {
                    return Err(StoreError::Validation(format!(
                        "{}.{} must be >= {min_v}",
                        spec.group, spec.key
                    )));
                }
                if let Some(max_v) = spec.max_val
                    && fv > max_v
                {
                    return Err(StoreError::Validation(format!(
                        "{}.{} must be <= {max_v}",
                        spec.group, spec.key
                    )));
                }
                Ok(json!(fv))
            }
            _ => {
                let s = match raw {
                    Value::String(s) => s.trim().to_string(),
                    other => other.to_string().trim().to_string(),
                };
                if matches!(spec.key.as_str(), "target_website" | "api_endpoint_url")
                    && !s.is_empty()
                    && !validate_external_url(&s, true)
                {
                    return Err(StoreError::Validation(format!(
                        "{}.{} must be a valid safe http(s) URL",
                        spec.group, spec.key
                    )));
                }
                if !spec.choices.is_empty() && !spec.choices.iter().any(|c| c == &s) {
                    return Err(StoreError::Validation(format!(
                        "{}.{} must be one of {:?}",
                        spec.group, spec.key, spec.choices
                    )));
                }
                Ok(Value::String(s))
            }
        }
    }

    pub fn get(&self, group: &str, key: &str) -> Result<Value, StoreError> {
        self.load_latest_from_db();
        let guard = self.values.read();
        guard
            .get(&(group.to_string(), key.to_string()))
            .cloned()
            .ok_or_else(|| StoreError::NotFound(format!("Unknown parameter '{group}.{key}'")))
    }

    pub fn get_all(&self) -> Vec<Value> {
        self.load_latest_from_db();
        let guard = self.values.read();
        self.specs
            .iter()
            .map(|(k, spec)| {
                let mut v = serde_json::to_value(spec).unwrap_or(Value::Null);
                if let Value::Object(ref mut map) = v {
                    map.insert(
                        "value".into(),
                        guard.get(k).cloned().unwrap_or_else(|| spec.default.clone()),
                    );
                }
                v
            })
            .collect()
    }

    pub fn set_parameter(
        &self,
        group: &str,
        key: &str,
        new_value: Value,
        actor: &str,
        reason: &str,
    ) -> Result<ParameterChange, StoreError> {
        let lookup = (group.to_string(), key.to_string());
        let spec = self
            .specs
            .get(&lookup)
            .ok_or_else(|| StoreError::NotFound(format!("Unknown parameter '{group}.{key}'")))?;
        let validated = self.validate_value(spec, &new_value)?;
        let old_val = {
            let guard = self.values.read();
            guard
                .get(&lookup)
                .cloned()
                .unwrap_or_else(|| spec.default.clone())
        };

        let cid = format!("prm_{}", &Uuid::new_v4().simple().to_string()[..10]);
        let old_json = serde_json::to_string(&old_val).unwrap_or_else(|_| "null".into());
        let new_json = serde_json::to_string(&validated).unwrap_or_else(|_| "null".into());

        scoped_connection(&self.db_path, false, 8.0, |conn| {
            initialize_schema(conn)?;
            conn.execute(
                "INSERT INTO parameter_history (
                    change_id, param_group, param_key, old_value_json, new_value_json,
                    actor, reason, requires_retrain
                 ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                params![
                    &cid,
                    group,
                    key,
                    &old_json,
                    &new_json,
                    actor,
                    reason,
                    spec.requires_retrain
                ],
            )?;
            Ok(())
        })?;

        self.values.write().insert(lookup, validated.clone());
        *self.last_db_sig.lock() = std::fs::metadata(&self.db_path)
            .ok()
            .and_then(|m| m.modified().ok().map(|t| (t, m.len())));

        Ok(ParameterChange {
            change_id: cid,
            group: group.into(),
            key: key.into(),
            old_value: old_val,
            new_value: validated,
            requires_retrain: spec.requires_retrain,
            actor: actor.into(),
            reason: reason.into(),
        })
    }
}
