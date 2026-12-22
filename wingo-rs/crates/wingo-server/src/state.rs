use parking_lot::{Mutex, RwLock};
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use wingo_ingest::clock::{now_ist_string, TimeService, IST_DISPLAY_LABEL};
use wingo_ingest::sources::{build_default_source_registry, MultiSourceIngestionManager};
use wingo_ingest::telegram::AlertConfig;
use wingo_ingest::ws_client::WinGoWebSocketClient;
use wingo_math::hedging::{compute_dual_leg_hedge, HedgeInput};
use wingo_math::hmm::WinGoRegimeHMM;
use wingo_math::markov::{MarkovHyperParams, MultiParamMarkovModel};
use wingo_store::auth::RBACManager;
use wingo_store::backup_dr::BackupDRManager;
use wingo_store::parameters::ParameterManager;
use wingo_store::repository::load_records;

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub db_path: PathBuf,
    pub tunnel_secret: String,
    pub trust_cf_headers: bool,
    pub hardened_mode: bool,
    pub rate_limit_per_min: usize,
    pub ml_sidecar_url: Option<String>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        let env_flag = |k: &str| std::env::var(k).is_ok_and(|v| v == "1");
        Self {
            db_path: wingo_store::get_db_path(),
            tunnel_secret: std::env::var("WINGO_TUNNEL_SHARED_SECRET").unwrap_or_default(),
            trust_cf_headers: env_flag("WINGO_TRUST_CF_HEADERS"),
            hardened_mode: env_flag("WINGO_PUBLIC_HARDENED"),
            rate_limit_per_min: 180,
            ml_sidecar_url: std::env::var("WINGO_ML_SIDECAR_URL")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
        }
    }
}

pub struct SlidingRateLimiter {
    max_requests: usize,
    max_clients: usize,
    hits: Mutex<HashMap<String, VecDeque<Instant>>>,
    ops: AtomicU64,
}

impl SlidingRateLimiter {
    pub fn new(max_requests_per_min: usize, max_clients: usize) -> Self {
        Self {
            max_requests: max_requests_per_min.max(1),
            max_clients: max_clients.max(128),
            hits: Mutex::new(HashMap::new()),
            ops: AtomicU64::new(0),
        }
    }

    pub fn allow(&self, client_key: &str) -> bool {
        let now = Instant::now();
        let cutoff = now.checked_sub(Duration::from_secs(60)).unwrap_or(now);
        let mut map = self.hits.lock();
        let op = self.ops.fetch_add(1, Ordering::Relaxed) + 1;
        if op.is_multiple_of(256) || map.len() > self.max_clients {
            map.retain(|_, dq| dq.back().is_some_and(|&t| t >= cutoff));
            while map.len() > self.max_clients {
                if let Some(oldest) = map
                    .iter()
                    .min_by_key(|(_, dq)| dq.back().copied().unwrap_or(cutoff))
                    .map(|(k, _)| k.clone())
                {
                    map.remove(&oldest);
                } else {
                    break;
                }
            }
        }
        let dq = map.entry(client_key.to_string()).or_default();
        while dq.front().is_some_and(|&t| t < cutoff) {
            dq.pop_front();
        }
        if dq.len() >= self.max_requests {
            return false;
        }
        dq.push_back(now);
        true
    }
}

pub struct RuntimeMetrics {
    pub ingestion_success_total: AtomicU64,
    pub ingestion_error_total: AtomicU64,
    pub inference_runs_total: AtomicU64,
    pub backup_runs_total: AtomicU64,
    pub auth_denied_total: AtomicU64,
    latencies_ms: Mutex<VecDeque<f64>>,
}

impl Default for RuntimeMetrics {
    fn default() -> Self {
        Self {
            ingestion_success_total: AtomicU64::new(0),
            ingestion_error_total: AtomicU64::new(0),
            inference_runs_total: AtomicU64::new(0),
            backup_runs_total: AtomicU64::new(0),
            auth_denied_total: AtomicU64::new(0),
            latencies_ms: Mutex::new(VecDeque::with_capacity(500)),
        }
    }
}

impl RuntimeMetrics {
    pub fn record_latency_ms(&self, ms: f64) {
        let mut q = self.latencies_ms.lock();
        if q.len() >= 500 {
            q.pop_front();
        }
        q.push_back(ms.max(0.0));
    }

    pub fn render_prometheus(&self) -> String {
        let q = self.latencies_ms.lock();
        let avg_ms = if q.is_empty() {
            0.0
        } else {
            q.iter().sum::<f64>() / q.len() as f64
        };
        format!(
            "# TYPE wingo_ingestion_success_total counter\n\
             wingo_ingestion_success_total {}\n\
             # TYPE wingo_ingestion_error_total counter\n\
             wingo_ingestion_error_total {}\n\
             # TYPE wingo_inference_runs_total counter\n\
             wingo_inference_runs_total {}\n\
             # TYPE wingo_backup_runs_total counter\n\
             wingo_backup_runs_total {}\n\
             # TYPE wingo_auth_denied_total counter\n\
             wingo_auth_denied_total {}\n\
             # TYPE wingo_api_latency_ms_avg gauge\n\
             wingo_api_latency_ms_avg {:.3}\n",
            self.ingestion_success_total.load(Ordering::Relaxed),
            self.ingestion_error_total.load(Ordering::Relaxed),
            self.inference_runs_total.load(Ordering::Relaxed),
            self.backup_runs_total.load(Ordering::Relaxed),
            self.auth_denied_total.load(Ordering::Relaxed),
            avg_ms,
        )
    }
}

pub struct AppState {
    pub config: ServerConfig,
    pub params: ParameterManager,
    pub rbac: RBACManager,
    pub backups: BackupDRManager,
    pub limiter: SlidingRateLimiter,
    pub metrics: RuntimeMetrics,
    pub time_service: TimeService,
    pub source_manager: MultiSourceIngestionManager,
    pub ws_client: Mutex<WinGoWebSocketClient>,
    pub http: reqwest::Client,
    pub fetcher_running: AtomicBool,
    pub fetcher_paused: AtomicBool,
    pub trainer_running: AtomicBool,
    pub telegram_config: RwLock<AlertConfig>,
    pub latest_forecast: RwLock<Option<Value>>,
    pub watchdog_components: RwLock<HashMap<String, Value>>,
    pub shutdown_notify: Arc<tokio::sync::Notify>,
}

impl AppState {
    pub fn new(config: ServerConfig) -> Arc<Self> {
        let sources = build_default_source_registry(30, None, None);
        let source_manager = MultiSourceIngestionManager::new(sources, 3, 45.0)
            .expect("default sources are TLS-verified");
        let backup_root = config
            .db_path
            .parent()
            .and_then(|p| p.parent())
            .map(|p| p.join("backups").join("dr_snapshots"));
        let http = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(10))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());

        let mut comps = HashMap::new();
        comps.insert("api".into(), json!({"state":"CLOSED","failures":0}));
        comps.insert("database".into(), json!({"state":"CLOSED","failures":0}));

        Arc::new(Self {
            params: ParameterManager::new(config.db_path.clone()),
            rbac: RBACManager::new(config.db_path.clone()),
            backups: BackupDRManager::new(config.db_path.clone(), backup_root),
            limiter: SlidingRateLimiter::new(config.rate_limit_per_min, 4096),
            metrics: RuntimeMetrics::default(),
            time_service: TimeService::new(5000.0),
            source_manager,
            ws_client: Mutex::new(WinGoWebSocketClient::new(None)),
            http,
            fetcher_running: AtomicBool::new(false),
            fetcher_paused: AtomicBool::new(false),
            trainer_running: AtomicBool::new(false),
            telegram_config: RwLock::new(AlertConfig::default()),
            latest_forecast: RwLock::new(None),
            watchdog_components: RwLock::new(comps),
            shutdown_notify: Arc::new(tokio::sync::Notify::new()),
            config,
        })
    }

    pub fn heartbeat(&self, component: &str, ok: bool, detail: &str) {
        let mut map = self.watchdog_components.write();
        map.insert(
            component.to_string(),
            json!({
                "state": if ok { "CLOSED" } else { "OPEN" },
                "detail": detail,
                "updated_at_ist": now_ist_string(),
            }),
        );
    }

    pub async fn try_sidecar_get_result(&self, path: &str) -> Result<Value, String> {
        let Some(base) = self.config.ml_sidecar_url.as_ref() else {
            return Err("ml_sidecar_unconfigured".into());
        };
        let url = format!("{}{}", base.trim_end_matches('/'), path);
        let mut req = self.http.get(url).timeout(Duration::from_secs(3));
        if let Ok(sec) = std::env::var("WINGO_ML_SIDECAR_SECRET") {
            let trimmed = sec.trim();
            if !trimmed.is_empty() {
                req = req.header("X-WinGo-Sidecar-Secret", trimmed);
            }
        }
        let resp = req
            .send()
            .await
            .map_err(|_| "ml_sidecar_unreachable_or_timeout".to_string())?;
        if !resp.status().is_success() {
            return Err(format!("ml_sidecar_http_{}", resp.status().as_u16()));
        }
        resp.json::<Value>()
            .await
            .map_err(|_| "ml_sidecar_invalid_json".to_string())
    }

    pub async fn try_sidecar_get(&self, path: &str) -> Option<Value> {
        self.try_sidecar_get_result(path).await.ok()
    }

    pub async fn try_sidecar_post_result(&self, path: &str, body: &Value) -> Result<Value, String> {
        let Some(base) = self.config.ml_sidecar_url.as_ref() else {
            return Err("ml_sidecar_unconfigured".into());
        };
        let url = format!("{}{}", base.trim_end_matches('/'), path);
        let mut req = self.http.post(url).timeout(Duration::from_secs(30)).json(body);
        if let Ok(sec) = std::env::var("WINGO_ML_SIDECAR_SECRET") {
            let trimmed = sec.trim();
            if !trimmed.is_empty() {
                req = req.header("X-WinGo-Sidecar-Secret", trimmed);
            }
        }
        let resp = req
            .send()
            .await
            .map_err(|_| "ml_sidecar_unreachable_or_timeout".to_string())?;
        if !resp.status().is_success() {
            return Err(format!("ml_sidecar_http_{}", resp.status().as_u16()));
        }
        resp.json::<Value>()
            .await
            .map_err(|_| "ml_sidecar_invalid_json".to_string())
    }

    pub async fn try_sidecar_post(&self, path: &str, body: &Value) -> Option<Value> {
        self.try_sidecar_post_result(path, body).await.ok()
    }

    pub fn compute_rust_fallback_forecast(&self) -> Value {
        self.compute_rust_fallback_forecast_with_reason(None)
    }

    pub fn compute_rust_fallback_forecast_with_reason(&self, degraded_reason: Option<&str>) -> Value {
        let recs = load_records(&self.config.db_path, None, Some(2000)).unwrap_or_default();
        let digits: Vec<u8> = recs.iter().map(|r| r.number).collect();
        let last_period = recs.last().map(|r| r.period.clone()).unwrap_or_default();
        let next_period = wingo_core::temporal::advance_yaarwin_period(&last_period, 1)
            .unwrap_or_else(|| format!("{last_period}+1"));

        let mut mk = MultiParamMarkovModel::new(MarkovHyperParams::default(), false);
        mk.fit_sequence(&digits, None, Some(false));
        let hor = mk.predict_horizon(Some(&digits), 5);
        let h1 = &hor[0];

        let mut hmm = WinGoRegimeHMM::new();
        hmm.fit(&digits);
        let regime = hmm.decode_regime(&digits);

        let mut digit_pairs: Vec<(u8, f64)> = h1
            .digit_probs
            .iter()
            .enumerate()
            .map(|(d, &p)| (d as u8, p))
            .collect();
        digit_pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top3: Vec<(u8, f64)> = digit_pairs.into_iter().take(3).collect();
        let top3_json: Vec<Value> = top3
            .iter()
            .map(|(d, p)| json!({"digit": d, "prob": (p * 10000.0).round() / 10000.0}))
            .collect();

        let p_size = h1.big_prob.max(h1.small_prob);
        let p_col = h1.red_prob.max(h1.green_prob);
        let hedge = compute_dual_leg_hedge(
            &HedgeInput {
                predicted_size: h1.predicted_size.clone(),
                predicted_size_prob: p_size,
                predicted_color: h1.predicted_color.clone(),
                predicted_color_prob: p_col,
                top3_digits: top3,
            },
            100.0,
            true,
            true,
        );

        let generated_at = now_ist_string();
        let reason = degraded_reason.unwrap_or("ml_sidecar_unavailable");
        let regime_val = serde_json::to_value(&regime).unwrap_or(Value::Null);
        let hedge_val = serde_json::to_value(&hedge).unwrap_or(Value::Null);
        let regime_info = json!({
            "regime": regime_val.get("active_regime").and_then(Value::as_str).unwrap_or("DIFFUSION"),
            "p_momentum": regime_val.get("regime_probs").and_then(|p| p.get("MOMENTUM").or_else(|| p.get("momentum"))).and_then(Value::as_f64).unwrap_or(0.33),
            "p_alternation": regime_val.get("regime_probs").and_then(|p| p.get("ALTERNATION").or_else(|| p.get("alternation"))).and_then(Value::as_f64).unwrap_or(0.33),
            "p_diffusion": regime_val.get("regime_probs").and_then(|p| p.get("DIFFUSION").or_else(|| p.get("diffusion"))).and_then(Value::as_f64).unwrap_or(0.34),
        });
        let snap = json!({
            "engine": "rust_markov_hmm_fallback",
            "generated_at_ist": generated_at,
            "timezone": IST_DISPLAY_LABEL,
            "last_settled_period": last_period,
            "next_1": {
                "period": next_period,
                "expected_draw_time_ist": wingo_ingest::clock::format_ist_timestamp(chrono::Utc::now() + chrono::Duration::seconds(30)),
                "predicted_digit": h1.predicted_digit,
                "predicted_size": h1.predicted_size,
                "predicted_size_prob": (p_size * 10000.0).round() / 10000.0,
                "predicted_color": h1.predicted_color,
                "predicted_color_prob": (p_col * 10000.0).round() / 10000.0,
                "top3_digits": top3_json,
                "confidence_tier": if p_size >= 0.62 { "A Tier" } else { "MODERATE" },
                "effective_order": h1.effective_order,
            },
            "horizon": hor,
            "predictions": hor,
            "regime": regime_val,
            "regime_info": regime_info,
            "circuit_breaker": {
                "is_tripped": false,
                "reason": "CPU fallback active — Python CUDA sidecar unavailable",
            },
            "hedging": hedge_val,
            "sniper_optimization": {
                "status": "FALLBACK_STANDBY",
                "recommended_stake": "0u (Fallback)",
                "dual_leg_hedge": hedge_val,
            },
            "provenance": {
                "source": "rust_cpu_fallback",
                "engine": "rust_markov_hmm_fallback",
                "cuda_available": false,
                "degraded": true,
                "degraded_reason": reason,
                "generated_at_ist": generated_at,
            },
        });
        *self.latest_forecast.write() = Some(snap.clone());
        self.metrics
            .inference_runs_total
            .fetch_add(1, Ordering::Relaxed);
        snap
    }
}
