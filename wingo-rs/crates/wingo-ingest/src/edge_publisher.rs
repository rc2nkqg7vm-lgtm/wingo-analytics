use crate::clock::{now_ist_string, IST_DISPLAY_LABEL};
use crate::IngestError;
use hmac::{Hmac, Mac};
use serde_json::{json, Value};
use sha2::Sha256;
use std::collections::HashMap;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use subtle::ConstantTimeEq;
use wingo_core::security::validate_external_url;

type HmacSha256 = Hmac<Sha256>;

pub fn sign_edge_payload(
    body_bytes: &[u8],
    secret: &str,
    timestamp: Option<i64>,
) -> Result<(String, String), IngestError> {
    if secret.is_empty() {
        return Err(IngestError::Validation("HMAC secret must be non-empty".into()));
    }
    let ts = timestamp.unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0)
    });
    let ts_str = ts.to_string();
    let mut mac = HmacSha256::new_from_slice(secret.as_bytes())
        .map_err(|e| IngestError::Validation(e.to_string()))?;
    mac.update(ts_str.as_bytes());
    mac.update(b".");
    mac.update(body_bytes);
    let digest = hex::encode(mac.finalize().into_bytes());
    Ok((ts_str.clone(), format!("t={ts_str},v1={digest}")))
}

pub fn verify_edge_signature(
    body_bytes: &[u8],
    secret: &str,
    header: &str,
    max_skew_s: f64,
    now_ts: Option<f64>,
) -> bool {
    if secret.is_empty() || header.is_empty() {
        return false;
    }
    let mut parts: HashMap<&str, &str> = HashMap::new();
    for item in header.split(',') {
        if let Some((k, v)) = item.split_once('=') {
            parts.insert(k.trim(), v.trim());
        }
    }
    let (Some(ts_raw), Some(v1_raw)) = (parts.get("t"), parts.get("v1")) else {
        return false;
    };
    let Ok(ts_val) = ts_raw.parse::<i64>() else {
        return false;
    };
    if !max_skew_s.is_finite() || max_skew_s < 0.0 {
        return false;
    }
    let now = now_ts.unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0)
    });
    if !now.is_finite() || (now - (ts_val as f64)).abs() > max_skew_s {
        return false;
    }
    let Ok((_, expected_hdr)) = sign_edge_payload(body_bytes, secret, Some(ts_val)) else {
        return false;
    };
    let Some((_, expected_v1)) = expected_hdr.split_once(",v1=") else {
        return false;
    };
    let v1_norm = v1_raw.trim().to_ascii_lowercase();
    v1_norm.len() == expected_v1.len()
        && bool::from(v1_norm.as_bytes().ct_eq(expected_v1.as_bytes()))
}

pub fn build_sanitized_public_snapshot(
    forecast: &Value,
    recent_draws: &[Value],
    scorecard: &Value,
    clock: &Value,
    max_draws: usize,
) -> Value {
    let draws_limit = max_draws.clamp(1, 50);
    let sanitized_draws: Vec<Value> = recent_draws
        .iter()
        .rev()
        .take(draws_limit)
        .rev()
        .filter_map(|d| {
            let num = d.get("number").and_then(Value::as_i64)?;
            let period = d.get("period").and_then(Value::as_str).unwrap_or("");
            if period.is_empty() {
                return None;
            }
            Some(json!({
                "period": period,
                "number": num,
                "big_small": d.get("big_small").and_then(Value::as_str).unwrap_or(if num >= 5 { "Big" } else { "Small" }),
                "color": d.get("color").or_else(|| d.get("colors")).and_then(Value::as_str).unwrap_or(""),
            }))
        })
        .collect();

    let next1_raw = forecast
        .get("next_1")
        .or_else(|| forecast.get("forecast").and_then(|f| f.get("next_1")))
        .unwrap_or(&Value::Null);
    let gate_obj = forecast
        .get("sniper_pareto_gate")
        .or_else(|| forecast.get("sniper_gate"));
    let raw_tier = gate_obj
        .and_then(|g| g.get("conviction_tier"))
        .and_then(Value::as_str)
        .or_else(|| next1_raw.get("confidence_tier").and_then(Value::as_str))
        .unwrap_or("MODERATE");
    let tier_up = raw_tier.to_ascii_uppercase();
    let public_tier = if tier_up.contains("SNIPER") || tier_up.contains("A+") || tier_up.contains("HIGH") {
        "SNIPER"
    } else if tier_up.contains("ABSTAIN") || tier_up.contains("STANDBY") || tier_up.contains("C TIER") {
        "MODERATE"
    } else if tier_up.contains("A TIER") {
        "HIGH"
    } else {
        "MODERATE"
    };

    let top3: Vec<i64> = next1_raw
        .get("top3_digits")
        .or_else(|| next1_raw.get("top_3_digits"))
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .take(3)
                .filter_map(|x| x.get("digit").and_then(Value::as_i64).or_else(|| x.as_i64()))
                .filter(|&d| (0..=9).contains(&d))
                .collect()
        })
        .unwrap_or_default();

    let next1_summary = if next1_raw.is_object() {
        json!({
            "target_period": next1_raw.get("period").and_then(Value::as_str).unwrap_or(""),
            "expected_draw_time_ist": next1_raw.get("expected_draw_time_ist").and_then(Value::as_str).unwrap_or(""),
            "predicted_size": next1_raw.get("predicted_size").and_then(Value::as_str).unwrap_or("Big"),
            "predicted_color": next1_raw.get("predicted_color").and_then(Value::as_str).unwrap_or("Green"),
            "top3_digits": top3,
            "conviction_tier": public_tier,
        })
    } else {
        Value::Null
    };

    let chips: Vec<Value> = scorecard
        .get("recent_chips")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .rev()
                .take(10)
                .rev()
                .map(|c| {
                    json!({
                        "period": c.get("period").and_then(Value::as_str).unwrap_or(""),
                        "predicted_size": c.get("predicted_size").and_then(Value::as_str).unwrap_or(""),
                        "hit": c.get("hit").and_then(Value::as_bool).unwrap_or(false),
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    let generated_at = forecast
        .get("generated_at_ist")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(now_ist_string);

    json!({
        "schema_version": 1,
        "generated_at_ist": generated_at,
        "timezone": IST_DISPLAY_LABEL,
        "clock": {
            "period": clock.get("period").and_then(Value::as_str).unwrap_or(""),
            "countdown_s": clock.get("countdown_s").and_then(Value::as_i64).unwrap_or(0),
            "phase": clock.get("phase").and_then(Value::as_str).unwrap_or("OPEN"),
            "server_time_ist": clock.get("server_time_ist").and_then(Value::as_str).unwrap_or(&now_ist_string()),
            "synced": clock.get("synced").or_else(|| clock.get("synchronized")).and_then(Value::as_bool).unwrap_or(false),
            "offset_ms": clock.get("offset_ms").and_then(Value::as_f64).unwrap_or(0.0),
        },
        "recent_draws": sanitized_draws,
        "next_1_summary": next1_summary,
        "scorecard": {
            "total_audited": scorecard.get("total_audited").and_then(Value::as_i64).unwrap_or(0),
            "size_accuracy_pct": scorecard.get("size_accuracy_pct").and_then(Value::as_f64).unwrap_or(50.0),
            "color_accuracy_pct": scorecard.get("color_accuracy_pct").and_then(Value::as_f64).unwrap_or(40.0),
            "top3_accuracy_pct": scorecard.get("top3_accuracy_pct").and_then(Value::as_f64).unwrap_or(30.0),
            "recent_chips": chips,
        }
    })
}

pub struct EdgeSnapshotPublisher {
    http: reqwest::Client,
    publish_url: String,
    secret: String,
}

impl EdgeSnapshotPublisher {
    pub fn new(publish_url: String, secret: String) -> Result<Self, IngestError> {
        if !validate_external_url(&publish_url, true) {
            return Err(IngestError::Validation(format!(
                "Invalid or unsafe edge publish_url '{publish_url}'"
            )));
        }
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(5))
            .redirect(reqwest::redirect::Policy::none())
            .build()?;
        Ok(Self {
            http,
            publish_url,
            secret,
        })
    }

    pub async fn publish(&self, snapshot: &Value) -> Result<(), IngestError> {
        let body = serde_json::to_vec(snapshot)
            .map_err(|e| IngestError::Validation(e.to_string()))?;
        let (ts_str, sig_hdr) = sign_edge_payload(&body, &self.secret, None)?;
        self.http
            .post(&self.publish_url)
            .header("Content-Type", "application/json")
            .header("X-WinGo-Signature", sig_hdr)
            .header("X-WinGo-Timestamp", ts_str)
            .body(body)
            .send()
            .await?
            .error_for_status()?;
        Ok(())
    }
}
