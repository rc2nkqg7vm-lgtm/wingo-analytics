use crate::IngestError;
use chrono::Utc;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceDescriptor {
    pub source_id: String,
    pub label: String,
    pub source_type: String,
    pub priority: i32,
    pub channel_id: String,
    pub endpoint_url: Option<String>,
    pub ws_url: Option<String>,
    pub type_id: i32,
    pub verify_tls: bool,
    pub enabled: bool,
    pub role: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceHealth {
    pub source_id: String,
    pub state: String,
    pub success_count: usize,
    pub failure_count: usize,
    pub consecutive_failures: usize,
    pub last_latency_ms: f64,
    pub last_error: Option<String>,
    pub last_success_utc: Option<String>,
    pub reliability_score: f64,
}

struct InternalHealth {
    health: SourceHealth,
    circuit_open_until: Option<Instant>,
}

struct ManagerState {
    sources: HashMap<String, SourceDescriptor>,
    health: HashMap<String, InternalHealth>,
    active_source_id: Option<String>,
}

pub fn build_default_source_registry(
    type_id: i32,
    custom_http_url: Option<String>,
    ws_url: Option<String>,
) -> Vec<SourceDescriptor> {
    let ch = match type_id {
        30 => "wingo_30s".to_string(),
        1 => "wingo_1m".to_string(),
        2 => "wingo_3m".to_string(),
        3 => "wingo_5m".to_string(),
        other => format!("wingo_t{other}"),
    };
    let mut sources = vec![
        SourceDescriptor {
            source_id: "yaarwin_primary".into(),
            label: format!("YaarWin API Primary ({ch})"),
            source_type: "yaarwin".into(),
            priority: 1,
            channel_id: ch.clone(),
            endpoint_url: Some("https://api.yaarwapi62in.com/api/webapi/GetNoaverageEmerdList".into()),
            ws_url,
            type_id,
            verify_tls: true,
            enabled: true,
            role: "primary".into(),
        },
        SourceDescriptor {
            source_id: "yaarwin_secondary_mirror".into(),
            label: "YaarWin Official Web API Secondary".into(),
            source_type: "yaarwin".into(),
            priority: 2,
            channel_id: ch.clone(),
            endpoint_url: Some("https://api.yaarwapi62in.com/api/webapi/GetNoaverageEmerdList".into()),
            ws_url: None,
            type_id,
            verify_tls: true,
            enabled: true,
            role: "secondary".into(),
        },
    ];
    if let Some(url) = custom_http_url.filter(|s| !s.trim().is_empty()) {
        sources.push(SourceDescriptor {
            source_id: "custom_http_authorized".into(),
            label: "Authorized Custom HTTP Feed".into(),
            source_type: "http".into(),
            priority: 3,
            channel_id: ch,
            endpoint_url: Some(url),
            ws_url: None,
            type_id,
            verify_tls: true,
            enabled: true,
            role: "secondary".into(),
        });
    }
    sources
}

pub struct MultiSourceIngestionManager {
    failure_threshold: usize,
    circuit_cooldown_s: f64,
    state: Mutex<ManagerState>,
}

impl MultiSourceIngestionManager {
    pub fn new(
        sources: Vec<SourceDescriptor>,
        failure_threshold: usize,
        circuit_cooldown_s: f64,
    ) -> Result<Self, IngestError> {
        for s in &sources {
            if !s.verify_tls {
                return Err(IngestError::Validation(format!(
                    "Insecure TLS (verify_tls=false) is prohibited for source '{}'",
                    s.source_id
                )));
            }
        }
        let mut map = HashMap::new();
        let mut health = HashMap::new();
        for s in sources {
            let id = s.source_id.clone();
            health.insert(
                id.clone(),
                InternalHealth {
                    health: SourceHealth {
                        source_id: id.clone(),
                        state: "STANDBY".into(),
                        success_count: 0,
                        failure_count: 0,
                        consecutive_failures: 0,
                        last_latency_ms: 0.0,
                        last_error: None,
                        last_success_utc: None,
                        reliability_score: 1.0,
                    },
                    circuit_open_until: None,
                },
            );
            map.insert(id, s);
        }
        let mgr = Self {
            failure_threshold: failure_threshold.max(1),
            circuit_cooldown_s: circuit_cooldown_s.max(1.0),
            state: Mutex::new(ManagerState {
                sources: map,
                health,
                active_source_id: None,
            }),
        };
        {
            let mut st = mgr.state.lock();
            st.active_source_id = Self::pick_best_locked(&st);
        }
        Ok(mgr)
    }

    fn pick_best_locked(st: &ManagerState) -> Option<String> {
        let now = Instant::now();
        let mut enabled: Vec<&SourceDescriptor> =
            st.sources.values().filter(|s| s.enabled).collect();
        if enabled.is_empty() {
            return None;
        }
        enabled.sort_by(|a, b| a.priority.cmp(&b.priority).then(a.source_id.cmp(&b.source_id)));
        for src in &enabled {
            if let Some(ih) = st.health.get(&src.source_id) {
                let open = ih.circuit_open_until.is_some_and(|until| until > now);
                if !open {
                    return Some(src.source_id.clone());
                }
            }
        }
        enabled
            .into_iter()
            .min_by(|a, b| {
                let ua = st.health.get(&a.source_id).and_then(|h| h.circuit_open_until);
                let ub = st.health.get(&b.source_id).and_then(|h| h.circuit_open_until);
                ua.cmp(&ub)
                    .then(a.priority.cmp(&b.priority))
                    .then(a.source_id.cmp(&b.source_id))
            })
            .map(|s| s.source_id.clone())
    }

    pub fn set_source_enabled(&self, source_id: &str, enabled: bool) -> bool {
        let mut st = self.state.lock();
        let Some(src) = st.sources.get_mut(source_id) else {
            return false;
        };
        src.enabled = enabled;
        st.active_source_id = Self::pick_best_locked(&st);
        true
    }

    pub fn get_active_source(&self) -> Option<SourceDescriptor> {
        let mut st = self.state.lock();
        let best = Self::pick_best_locked(&st);
        st.active_source_id = best.clone();
        best.and_then(|id| st.sources.get(&id).cloned())
    }

    fn update_reliability(h: &mut SourceHealth) {
        let tot = h.success_count + h.failure_count;
        if tot == 0 {
            h.reliability_score = 1.0;
        } else {
            let base = h.success_count as f64 / tot as f64;
            let penalty = (0.1 * h.consecutive_failures as f64).min(0.5);
            h.reliability_score = ((base - penalty).max(0.0) * 10_000.0).round() / 10_000.0;
        }
    }

    pub fn record_success(&self, source_id: &str, latency_ms: f64) {
        let mut st = self.state.lock();
        if let Some(ih) = st.health.get_mut(source_id) {
            ih.health.success_count += 1;
            ih.health.consecutive_failures = 0;
            ih.health.last_latency_ms = latency_ms;
            ih.health.last_error = None;
            ih.health.last_success_utc = Some(Utc::now().to_rfc3339());
            ih.health.state = "HEALTHY".into();
            ih.circuit_open_until = None;
            Self::update_reliability(&mut ih.health);
        }
        st.active_source_id = Self::pick_best_locked(&st);
    }

    pub fn record_failure(&self, source_id: &str, err: &str) {
        let mut st = self.state.lock();
        if let Some(ih) = st.health.get_mut(source_id) {
            ih.health.failure_count += 1;
            ih.health.consecutive_failures += 1;
            ih.health.last_error = Some(err.chars().take(300).collect());
            if ih.health.consecutive_failures >= self.failure_threshold {
                ih.health.state = "CIRCUIT_OPEN".into();
                ih.circuit_open_until = Some(
                    Instant::now() + std::time::Duration::from_secs_f64(self.circuit_cooldown_s),
                );
            } else {
                ih.health.state = "DEGRADED".into();
            }
            Self::update_reliability(&mut ih.health);
        }
        st.active_source_id = Self::pick_best_locked(&st);
    }

    pub fn status(&self) -> Vec<SourceHealth> {
        let st = self.state.lock();
        let mut list: Vec<SourceHealth> = st.health.values().map(|ih| ih.health.clone()).collect();
        list.sort_by(|a, b| a.source_id.cmp(&b.source_id));
        list
    }
}
