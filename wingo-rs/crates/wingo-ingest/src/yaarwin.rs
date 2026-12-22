use crate::IngestError;
use md5::{Digest, Md5};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const EXCLUDED_KEYS: [&str; 4] = ["signature", "timestamp", "track", "xosoBettingData"];

pub fn sign_yaarwin_payload(body: &Map<String, Value>) -> String {
    let mut sorted = BTreeMap::new();
    for (k, v) in body {
        if EXCLUDED_KEYS.contains(&k.as_str()) {
            continue;
        }
        if v.is_null() || v.as_str() == Some("") {
            continue;
        }
        sorted.insert(k.clone(), v.clone());
    }
    let compact = serde_json::to_string(&sorted).unwrap_or_else(|_| "{}".into());
    let digest = Md5::digest(compact.as_bytes());
    hex::encode(digest).to_ascii_uppercase()
}

pub struct YaarWinClient {
    http: reqwest::Client,
    base_url: String,
}

impl YaarWinClient {
    pub fn new(base_url: Option<&str>, timeout_s: f64) -> Result<Self, IngestError> {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs_f64(timeout_s.max(1.0)))
            .https_only(true)
            .redirect(reqwest::redirect::Policy::none())
            .build()?;
        Ok(Self {
            http,
            base_url: base_url
                .unwrap_or("https://api.yaarwapi62in.com/api/webapi")
                .trim_end_matches('/')
                .to_string(),
        })
    }

    pub async fn fetch_recent_draws(&self, type_id: i32, page_size: i32) -> Result<Value, IngestError> {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let mut body = Map::new();
        body.insert("pageSize".into(), json!(page_size.clamp(1, 50)));
        body.insert("pageNo".into(), json!(1));
        body.insert("typeId".into(), json!(type_id));
        body.insert("language".into(), json!(0));
        body.insert("random".into(), json!(uuid::Uuid::new_v4().simple().to_string()));
        body.insert("timestamp".into(), json!(ts));
        let sig = sign_yaarwin_payload(&body);
        body.insert("signature".into(), json!(sig));

        let url = format!("{}/GetNoaverageEmerdList", self.base_url);
        let resp = self
            .http
            .post(url)
            .header("Origin", "https://yaarwin1.com")
            .header("Referer", "https://yaarwin1.com/")
            .header("tenant", "ar095")
            .json(&Value::Object(body))
            .send()
            .await?;
        let val = resp.json::<Value>().await?;
        Ok(val)
    }
}
