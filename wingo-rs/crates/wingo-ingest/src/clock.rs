use chrono::{DateTime, FixedOffset, NaiveDateTime, TimeZone, Utc};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

pub const IST_DISPLAY_LABEL: &str = "IST (UTC+05:30)";

pub fn ist_offset() -> FixedOffset {
    FixedOffset::east_opt(5 * 3600 + 30 * 60).expect("valid +05:30 offset")
}

pub fn format_ist_timestamp(dt: DateTime<Utc>) -> String {
    dt.with_timezone(&ist_offset())
        .format("%Y-%m-%d %H:%M:%S IST")
        .to_string()
}

pub fn now_ist_string() -> String {
    format_ist_timestamp(Utc::now())
}

pub fn parse_yaarwin_service_time_utc(raw: &str) -> Option<DateTime<Utc>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
        return Some(dt.with_timezone(&Utc));
    }
    for fmt in ["%Y-%m-%d %H:%M:%S%.f", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S"] {
        if let Ok(naive) = NaiveDateTime::parse_from_str(trimmed, fmt)
            && let Some(local_dt) = ist_offset().from_local_datetime(&naive).single()
        {
            return Some(local_dt.with_timezone(&Utc));
        }
    }
    None
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimestampEnvelope {
    pub provider_event_time_utc: String,
    pub server_response_time_utc: Option<String>,
    pub receipt_time_utc: String,
    pub ingestion_time_utc: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClockCalibrationSnapshot {
    pub source_id: String,
    pub offset_ms: f64,
    pub uncertainty_ms: f64,
    pub drift_ppm: f64,
    pub rtt_ms: f64,
    pub samples_collected: usize,
    pub synchronized: bool,
    pub last_calibrated_utc: String,
    pub stale_threshold_ms: f64,
    pub is_drifted: bool,
}

#[derive(Debug, Clone)]
struct Sample {
    local_utc_ms: f64,
    offset_ms: f64,
    rtt_ms: f64,
}

pub struct TimeService {
    stale_threshold_ms: f64,
    samples: RwLock<HashMap<String, VecDeque<Sample>>>,
}

impl Default for TimeService {
    fn default() -> Self {
        Self::new(5000.0)
    }
}

impl TimeService {
    pub fn new(stale_threshold_ms: f64) -> Self {
        Self {
            stale_threshold_ms: stale_threshold_ms.max(100.0),
            samples: RwLock::new(HashMap::new()),
        }
    }

    pub fn record_sample(&self, source_id: &str, server_utc: DateTime<Utc>, rtt_ms: f64) {
        let local_ms = Utc::now().timestamp_millis() as f64;
        let server_ms = server_utc.timestamp_millis() as f64;
        let offset_ms = server_ms - local_ms;
        let mut guard = self.samples.write();
        let dq = guard
            .entry(source_id.to_string())
            .or_insert_with(|| VecDeque::with_capacity(64));
        if dq.len() >= 64 {
            dq.pop_front();
        }
        dq.push_back(Sample {
            local_utc_ms: local_ms,
            offset_ms,
            rtt_ms: rtt_ms.max(0.0),
        });
    }

    pub fn snapshot(&self, source_id: &str) -> ClockCalibrationSnapshot {
        let guard = self.samples.read();
        let Some(dq) = guard.get(source_id) else {
            return ClockCalibrationSnapshot {
                source_id: source_id.into(),
                offset_ms: 0.0,
                uncertainty_ms: 0.0,
                drift_ppm: 0.0,
                rtt_ms: 0.0,
                samples_collected: 0,
                synchronized: false,
                last_calibrated_utc: Utc::now().to_rfc3339(),
                stale_threshold_ms: self.stale_threshold_ms,
                is_drifted: false,
            };
        };
        let n = dq.len();
        if n == 0 {
            return ClockCalibrationSnapshot {
                source_id: source_id.into(),
                offset_ms: 0.0,
                uncertainty_ms: 0.0,
                drift_ppm: 0.0,
                rtt_ms: 0.0,
                samples_collected: 0,
                synchronized: false,
                last_calibrated_utc: Utc::now().to_rfc3339(),
                stale_threshold_ms: self.stale_threshold_ms,
                is_drifted: false,
            };
        }
        let latest = dq.back().unwrap();
        let mean_offset = dq.iter().map(|s| s.offset_ms).sum::<f64>() / n as f64;
        let drift_ppm = if n >= 2 {
            let first = dq.front().unwrap();
            let dt_ms = (latest.local_utc_ms - first.local_utc_ms).max(1.0);
            ((latest.offset_ms - first.offset_ms) / dt_ms) * 1_000_000.0
        } else {
            0.0
        };
        let uncertainty = (latest.rtt_ms * 0.5).max(1.0);
        ClockCalibrationSnapshot {
            source_id: source_id.into(),
            offset_ms: (mean_offset * 100.0).round() / 100.0,
            uncertainty_ms: (uncertainty * 100.0).round() / 100.0,
            drift_ppm: (drift_ppm * 100.0).round() / 100.0,
            rtt_ms: (latest.rtt_ms * 100.0).round() / 100.0,
            samples_collected: n,
            synchronized: true,
            last_calibrated_utc: Utc::now().to_rfc3339(),
            stale_threshold_ms: self.stale_threshold_ms,
            is_drifted: mean_offset.abs() > self.stale_threshold_ms,
        }
    }
}
