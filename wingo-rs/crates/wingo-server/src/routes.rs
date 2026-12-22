use crate::middleware::{authorize_request, extract_verified_client_key, security_middleware, PeerIp};
use crate::state::AppState;
use axum::{
    extract::{Extension, Path, Query, State},
    http::{HeaderMap, StatusCode},
    middleware,
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use chrono::Utc;
use serde::Deserialize;
use serde_json::{json, Value};
use std::net::{IpAddr, Ipv4Addr};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use wingo_core::types::CanonicalRecord;
use wingo_ingest::clock::{now_ist_string, IST_DISPLAY_LABEL};
use wingo_ingest::edge_publisher::build_sanitized_public_snapshot;
use wingo_math::randomness::{binomial_balance, chi_square_uniformity};
use wingo_math::scorecard::audit_records;
use wingo_store::auth::AuditEvent;
use wingo_store::connection::scoped_connection;
use wingo_store::mlops::{acknowledge_alert, list_alerts, list_evaluations, list_experiments};
use wingo_store::repository::load_records;
use wingo_store::schema::{initialize_schema, table_exists};

type ApiResp = Result<Json<Value>, (StatusCode, Response)>;

fn err_resp(code: StatusCode, msg: &str) -> (StatusCode, Response) {
    let body = json!({"detail": msg}).to_string();
    (code, ([("Content-Type", "application/json")], body).into_response())
}

fn check_auth(
    state: &AppState,
    headers: &HeaderMap,
    peer_ip: Option<Extension<PeerIp>>,
    method: &str,
    path: &str,
    role: &str,
) -> Result<wingo_store::auth::AuthUser, (StatusCode, Response)> {
    let ip = peer_ip
        .map(|Extension(p)| p.0)
        .unwrap_or(IpAddr::V4(Ipv4Addr::UNSPECIFIED));
    authorize_request(state, headers, ip, method, path, role).map_err(|(code, raw)| {
        (code, ([("Content-Type", "application/json")], raw).into_response())
    })
}

pub fn build_router(state: Arc<AppState>) -> Router {
    let app = Router::new()
        .route("/health", get(health_root))
        .route("/health/live", get(health_live))
        .route("/health/ready", get(health_ready))
        .route("/metrics", get(prometheus_metrics))
        .route("/api/v1/feed", get(get_feed))
        .route("/api/v1/sources", get(get_sources))
        .route("/api/v1/time", get(get_time))
        .route("/api/v1/ingestion/start", post(ingestion_start))
        .route("/api/v1/ingestion/stop", post(ingestion_stop))
        .route("/api/v1/ingestion/pause", post(ingestion_pause))
        .route("/api/v1/ingestion/resume", post(ingestion_resume))
        .route("/api/v1/ingestion/reconnect", post(ingestion_reconnect))
        .route("/api/v1/ingestion/sync-now", post(ingestion_sync_now))
        .route("/api/v1/records", get(api_records))
        .route("/api/v1/analysis/statistical", get(api_statistical))
        .route("/api/v1/models/families", get(api_model_families))
        .route("/api/v1/models", get(api_list_models))
        .route("/api/v1/models/benchmark", post(api_benchmark))
        .route("/api/v1/gpu/status", get(api_gpu_status))
        .route("/api/v1/training/jobs", get(api_training_jobs))
        .route("/api/v1/training/jobs/{job_id}/{action}", post(api_training_job_action))
        .route("/api/v1/evaluation/ledger", get(api_evaluation_ledger))
        .route("/api/v1/experiments", get(api_experiments))
        .route("/api/v1/watchdog", get(api_watchdog))
        .route("/api/v1/notifications", get(api_notifications))
        .route("/api/v1/notifications/{alert_id}/ack", post(api_ack_notification))
        .route("/api/v1/parameters", get(api_get_parameters).post(api_set_parameter))
        .route("/api/v1/backups", get(api_list_backups))
        .route("/api/v1/backups/create", post(api_create_backup))
        .route("/api/v1/backups/{backup_id}/verify", post(api_verify_backup))
        .route("/api/v1/forecast/live", get(api_forecast_live))
        .route("/api/v1/training/live/status", get(api_live_training_status))
        .route("/api/v1/training/live/start", post(api_live_training_start))
        .route("/api/v1/training/live/stop", post(api_live_training_stop))
        .route("/api/v1/training/live/trigger", post(api_live_training_trigger))
        .route("/api/v1/system/status", get(api_system_status))
        .route("/api/v1/system/stop-all", post(api_system_stop_all))
        .route("/api/v1/telegram/status", get(api_telegram_status))
        .route("/api/v1/telegram/toggle", post(api_telegram_toggle))
        .route("/api/v1/telegram/mode", post(api_telegram_mode))
        .route("/api/v1/telegram/test", post(api_telegram_test))
        .route("/api/v1/public/projection", get(api_public_projection))
        .route("/api/v1/system/kill", post(api_system_kill))
        .with_state(state.clone());

    app.layer(middleware::from_fn_with_state(state, security_middleware))
}

async fn health_live() -> Json<Value> {
    Json(json!({
        "status": "alive",
        "timestamp_utc": Utc::now().to_rfc3339(),
        "timestamp_ist": now_ist_string(),
        "timezone": IST_DISPLAY_LABEL,
    }))
}

async fn health_ready(State(state): State<Arc<AppState>>) -> Response {
    let mut db_ok = true;
    let mut records_count = 0usize;
    if state.config.db_path.exists() {
        match scoped_connection(&state.config.db_path, true, 3.0, |conn| {
            if !table_exists(conn, "records")? {
                return Ok(0usize);
            }
            let cnt: i64 = conn.query_row("SELECT COUNT(*) FROM records", [], |r| r.get(0))?;
            Ok(cnt.max(0) as usize)
        }) {
            Ok(cnt) => records_count = cnt,
            Err(_) => db_ok = false,
        }
    }
    let status = if db_ok { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE };
    let body = json!({
        "status": if db_ok { "ready" } else { "not_ready" },
        "database_ok": db_ok,
        "records_count": records_count,
        "operational_mode": if db_ok { "NORMAL" } else { "DEGRADED" },
        "timestamp_utc": Utc::now().to_rfc3339(),
        "timestamp_ist": now_ist_string(),
        "timezone": IST_DISPLAY_LABEL,
    });
    (status, Json(body)).into_response()
}

async fn health_root(State(state): State<Arc<AppState>>) -> Response {
    let mut db_ok = true;
    let mut records_count = 0usize;
    if state.config.db_path.exists() {
        match scoped_connection(&state.config.db_path, true, 3.0, |conn| {
            if !table_exists(conn, "records")? {
                return Ok(0usize);
            }
            let cnt: i64 = conn.query_row("SELECT COUNT(*) FROM records", [], |r| r.get(0))?;
            Ok(cnt.max(0) as usize)
        }) {
            Ok(cnt) => records_count = cnt,
            Err(_) => db_ok = false,
        }
    }
    let sidecar_gpu = state
        .try_sidecar_get("/health")
        .await
        .and_then(|v| v.get("gpu").cloned())
        .unwrap_or_else(|| json!({"cuda_available": false, "device_name": "Rust CPU Engine", "vram_gb": 0.0}));
    let code = if db_ok { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE };
    (
        code,
        Json(json!({
            "status": if db_ok { "ready" } else { "degraded" },
            "database_ok": db_ok,
            "records_count": records_count,
            "operational_mode": if db_ok { "NORMAL" } else { "DEGRADED" },
            "gpu": sidecar_gpu,
            "timestamp_ist": now_ist_string(),
            "timezone": IST_DISPLAY_LABEL,
        })),
    )
        .into_response()
}

async fn prometheus_metrics(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
) -> Response {
    let ip_str = peer
        .as_ref()
        .map(|Extension(p)| p.0.to_string())
        .unwrap_or_else(|| "127.0.0.1".into());
    let (_, has_proxy_hdr, _) = extract_verified_client_key(
        &headers,
        &ip_str,
        &state.config.tunnel_secret,
        state.config.trust_cf_headers,
    );
    let auth_req = state
        .params
        .get("operations", "auth_required")
        .ok()
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if (state.config.hardened_mode || has_proxy_hdr || auth_req)
        && let Err((code, resp)) = check_auth(&state, &headers, peer, "GET", "/metrics", "Viewer")
    {
        return (code, resp).into_response();
    }
    state.metrics.render_prometheus().into_response()
}

#[derive(Deserialize)]
struct FeedQuery {
    limit: Option<usize>,
}

async fn get_feed(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
    Query(q): Query<FeedQuery>,
) -> ApiResp {
    check_auth(&state, &headers, peer, "GET", "/api/v1/feed", "Viewer")?;
    let limit = q.limit.unwrap_or(20).clamp(1, 200);
    let recs = load_records(&state.config.db_path, None, Some(limit)).unwrap_or_default();
    Ok(Json(json!({
        "status": {
            "running": state.fetcher_running.load(Ordering::Relaxed),
            "paused": state.fetcher_paused.load(Ordering::Relaxed),
            "last_period": recs.last().map(|r| r.period.clone()),
        },
        "recent_rounds": recs,
        "timezone": IST_DISPLAY_LABEL,
    })))
}

async fn get_sources(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
) -> ApiResp {
    check_auth(&state, &headers, peer, "GET", "/api/v1/sources", "Viewer")?;
    let ws_snap = state.ws_client.lock().status_snapshot();
    Ok(Json(json!({
        "sources": state.source_manager.status(),
        "websocket": ws_snap,
    })))
}

async fn get_time(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
) -> ApiResp {
    check_auth(&state, &headers, peer, "GET", "/api/v1/time", "Viewer")?;
    Ok(Json(json!({
        "time_calibration": state.time_service.snapshot("yaarwin_primary"),
        "utc_now": Utc::now().to_rfc3339(),
        "ist_now": now_ist_string(),
        "timezone": IST_DISPLAY_LABEL,
    })))
}

async fn ingestion_start(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
) -> ApiResp {
    let actor = check_auth(&state, &headers, peer, "POST", "/api/v1/ingestion/start", "Operator")?;
    state.fetcher_running.store(true, Ordering::Relaxed);
    state.fetcher_paused.store(false, Ordering::Relaxed);
    let _ = state.rbac.log_audit_event(AuditEvent {
        actor: &actor.username,
        role: &actor.role,
        action: "ingestion_start",
        resource: "/api/v1/ingestion/start",
        status: "ok",
        correlation_id: None,
        details: None,
    });
    Ok(Json(json!({"started": true, "running": true})))
}

async fn ingestion_stop(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
) -> ApiResp {
    let actor = check_auth(&state, &headers, peer, "POST", "/api/v1/ingestion/stop", "Operator")?;
    state.fetcher_running.store(false, Ordering::Relaxed);
    let _ = state.rbac.log_audit_event(AuditEvent {
        actor: &actor.username,
        role: &actor.role,
        action: "ingestion_stop",
        resource: "/api/v1/ingestion/stop",
        status: "ok",
        correlation_id: None,
        details: None,
    });
    Ok(Json(json!({"stopped": true, "running": false})))
}

async fn ingestion_pause(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
) -> ApiResp {
    check_auth(&state, &headers, peer, "POST", "/api/v1/ingestion/pause", "Operator")?;
    state.fetcher_paused.store(true, Ordering::Relaxed);
    Ok(Json(json!({"paused": true})))
}

async fn ingestion_resume(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
) -> ApiResp {
    check_auth(&state, &headers, peer, "POST", "/api/v1/ingestion/resume", "Operator")?;
    state.fetcher_paused.store(false, Ordering::Relaxed);
    Ok(Json(json!({"resumed": true})))
}

async fn ingestion_reconnect(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
) -> ApiResp {
    check_auth(&state, &headers, peer, "POST", "/api/v1/ingestion/reconnect", "Operator")?;
    Ok(Json(json!({"reconnect_result": {"active_source": state.source_manager.get_active_source()}})))
}

async fn ingestion_sync_now(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
) -> ApiResp {
    check_auth(&state, &headers, peer, "POST", "/api/v1/ingestion/sync-now", "Operator")?;
    Ok(Json(json!({"sync_result": {"ok": true, "timestamp_ist": now_ist_string()}})))
}

#[derive(Deserialize)]
struct RecordsQuery {
    channel_id: Option<String>,
    window: Option<String>,
    limit: Option<usize>,
}

async fn api_records(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
    Query(q): Query<RecordsQuery>,
) -> ApiResp {
    check_auth(&state, &headers, peer, "GET", "/api/v1/records", "Viewer")?;
    let limit = q.limit.unwrap_or(200).clamp(1, 5000);
    let recs = load_records(&state.config.db_path, q.channel_id.as_deref(), Some(limit)).unwrap_or_default();
    Ok(Json(json!({
        "count": recs.len(),
        "returned": recs.len(),
        "window": q.window.unwrap_or_else(|| "all".into()),
        "channel_id": q.channel_id,
        "records": recs,
    })))
}

#[derive(Deserialize)]
struct StatQuery {
    channel_id: Option<String>,
    window: Option<String>,
}

async fn api_statistical(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
    Query(q): Query<StatQuery>,
) -> ApiResp {
    check_auth(&state, &headers, peer, "GET", "/api/v1/analysis/statistical", "Viewer")?;
    let recs: Vec<CanonicalRecord> =
        load_records(&state.config.db_path, q.channel_id.as_deref(), None).unwrap_or_default();
    if recs.len() < 10 {
        return Ok(Json(json!({"status": "insufficient_data", "count": recs.len()})));
    }
    let digits: Vec<u8> = recs.iter().map(|r| r.number).collect();
    let chi2 = chi_square_uniformity(&digits);
    let binom = binomial_balance(&digits);
    let total_f = digits.len() as f64;
    let ent = chi2.map(|(_, counts)| {
        counts
            .iter()
            .filter(|&&c| c > 0)
            .map(|&c| {
                let p = (c as f64) / total_f;
                -p * p.log2()
            })
            .sum::<f64>()
    }).unwrap_or(0.0);
    Ok(Json(json!({
        "status": "completed",
        "mode": "retrospective_statistical_audit",
        "count": digits.len(),
        "window": q.window.unwrap_or_else(|| "all".into()),
        "chi_square_digits": chi2.map(|(stat, counts)| json!({"statistic": stat, "counts": counts})),
        "binomial_big_small": binom.map(|(big, small, p_big)| json!({"big": big, "small": small, "big_ratio": p_big})),
        "shannon_entropy": {"bits": ent, "max_bits": 10.0f64.log2()},
    })))
}

fn attach_provenance(mut val: Value, source: &str, engine: &str, cuda_available: bool, degraded: bool, reason: Option<&str>) -> Value {
    if let Some(obj) = val.as_object_mut() {
        obj.entry("provenance").or_insert_with(|| {
            json!({
                "source": source,
                "engine": engine,
                "cuda_available": cuda_available,
                "degraded": degraded,
                "degraded_reason": reason,
                "generated_at_ist": now_ist_string(),
            })
        });
    }
    val
}

async fn api_model_families(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
) -> ApiResp {
    check_auth(&state, &headers, peer, "GET", "/api/v1/models/families", "Viewer")?;
    match state.try_sidecar_get_result("/models/families").await {
        Ok(sidecar) => Ok(Json(attach_provenance(sidecar, "ml_sidecar", "python_model_catalog", true, false, None))),
        Err(reason) => Ok(Json(json!({
            "count": 3,
            "fast_core_families": ["markov_multi_param", "regime_hmm", "ppm_suffix_tree"],
            "families": [
                {"family_id": "markov_multi_param", "display_name": "Multi-Param Markov Chain", "category": "markov"},
                {"family_id": "regime_hmm", "display_name": "Hidden Markov Regime Model", "category": "hmm"},
                {"family_id": "ppm_suffix_tree", "display_name": "PPM Variable-Order Suffix Tree", "category": "markov"},
            ],
            "provenance": {
                "source": "rust_cpu_fallback",
                "engine": "rust_core_catalog",
                "cuda_available": false,
                "degraded": true,
                "degraded_reason": reason,
                "generated_at_ist": now_ist_string(),
            }
        }))),
    }
}

#[derive(Deserialize)]
struct ModelsQuery {
    family: Option<String>,
}

async fn api_list_models(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
    Query(q): Query<ModelsQuery>,
) -> ApiResp {
    check_auth(&state, &headers, peer, "GET", "/api/v1/models", "Viewer")?;
    let reg = wingo_store::mlops::ModelRegistry::new(state.config.db_path.clone());
    let rows = reg.list_models(q.family.as_deref()).unwrap_or_default();
    Ok(Json(json!({"count": rows.len(), "models": rows})))
}

async fn api_benchmark(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> ApiResp {
    let actor = check_auth(&state, &headers, peer, "POST", "/api/v1/models/benchmark", "Operator")?;
    match state.try_sidecar_post_result("/models/benchmark", &body).await {
        Ok(sidecar) => Ok(Json(attach_provenance(sidecar, "ml_sidecar", "python_benchmark", true, false, None))),
        Err(reason) => {
            let recs = load_records(&state.config.db_path, None, None).unwrap_or_default();
            let sc = audit_records(&recs);
            let _ = state.rbac.log_audit_event(AuditEvent {
                actor: &actor.username,
                role: &actor.role,
                action: "run_benchmark",
                resource: "/api/v1/models/benchmark",
                status: "completed_rust_fallback",
                correlation_id: None,
                details: None,
            });
            Ok(Json(json!({
                "status": "completed",
                "engine": "rust_markov_audit",
                "scorecard": sc,
                "provenance": {
                    "source": "rust_cpu_fallback",
                    "engine": "rust_markov_audit",
                    "cuda_available": false,
                    "degraded": true,
                    "degraded_reason": reason,
                    "generated_at_ist": now_ist_string(),
                }
            })))
        }
    }
}

async fn api_gpu_status(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
) -> ApiResp {
    check_auth(&state, &headers, peer, "GET", "/api/v1/gpu/status", "Viewer")?;
    match state.try_sidecar_get_result("/gpu/status").await {
        Ok(sidecar) => {
            let cuda = sidecar
                .get("hardware")
                .and_then(|h| h.get("cuda_available"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
            Ok(Json(attach_provenance(sidecar, "ml_sidecar", "python_gpu_manager", cuda, false, None)))
        }
        Err(reason) => Ok(Json(json!({
            "hardware": {"cuda_available": false, "device_name": "Rust CPU Engine", "vram_gb": 0.0},
            "jobs": [],
            "provenance": {
                "source": "rust_cpu_fallback",
                "engine": "rust_cpu_engine",
                "cuda_available": false,
                "degraded": true,
                "degraded_reason": reason,
                "generated_at_ist": now_ist_string(),
            }
        }))),
    }
}

#[derive(Deserialize)]
struct LedgerQuery {
    family: Option<String>,
    channel_id: Option<String>,
    limit: Option<usize>,
}

#[derive(Deserialize)]
struct ExperimentsQuery {
    study_name: Option<String>,
    limit: Option<usize>,
}

#[derive(Deserialize)]
struct NotificationsQuery {
    unacknowledged_only: Option<bool>,
    limit: Option<usize>,
}

async fn api_training_jobs(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
) -> ApiResp {
    check_auth(&state, &headers, peer, "GET", "/api/v1/training/jobs", "Viewer")?;
    if let Some(sidecar) = state.try_sidecar_get("/training/jobs").await {
        return Ok(Json(sidecar));
    }
    Ok(Json(json!({"jobs": []})))
}

async fn api_training_job_action(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
    Path((job_id, action)): Path<(String, String)>,
) -> ApiResp {
    let user = check_auth(
        &state,
        &headers,
        peer,
        "POST",
        "/api/v1/training/jobs/{job_id}/{action}",
        "Operator",
    )?;
    let act = action.to_ascii_lowercase();
    if !matches!(act.as_str(), "pause" | "resume" | "cancel") {
        return Err(err_resp(StatusCode::BAD_REQUEST, "Unsupported job action"));
    }
    if job_id.is_empty()
        || !job_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return Err(err_resp(StatusCode::BAD_REQUEST, "Invalid job_id format"));
    }
    if let Some(sidecar) = state
        .try_sidecar_post(&format!("/training/jobs/{job_id}/{act}"), &json!({}))
        .await
    {
        let act_name = format!("job_{act}");
        let _ = state.rbac.log_audit_event(AuditEvent {
            actor: &user.username,
            role: &user.role,
            action: &act_name,
            resource: &job_id,
            correlation_id: None,
            status: "ok",
            details: None,
        });
        return Ok(Json(sidecar));
    }
    Ok(Json(json!({"job_id": job_id, "action": act, "applied": false})))
}

async fn api_evaluation_ledger(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
    Query(q): Query<LedgerQuery>,
) -> ApiResp {
    check_auth(&state, &headers, peer, "GET", "/api/v1/evaluation/ledger", "Viewer")?;
    let rows = list_evaluations(
        &state.config.db_path,
        q.family.as_deref(),
        q.channel_id.as_deref(),
        q.limit.unwrap_or(100),
    )
    .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()))?;
    Ok(Json(json!({"count": rows.len(), "entries": rows})))
}

async fn api_experiments(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
    Query(q): Query<ExperimentsQuery>,
) -> ApiResp {
    check_auth(&state, &headers, peer, "GET", "/api/v1/experiments", "Viewer")?;
    let rows = list_experiments(
        &state.config.db_path,
        q.study_name.as_deref(),
        q.limit.unwrap_or(100),
    )
    .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()))?;
    Ok(Json(json!({"count": rows.len(), "experiments": rows})))
}

async fn api_watchdog(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
) -> ApiResp {
    check_auth(&state, &headers, peer, "GET", "/api/v1/watchdog", "Viewer")?;
    let comps = state.watchdog_components.read().clone();
    Ok(Json(json!({
        "operational_mode": "NORMAL",
        "components": comps,
        "timestamp_ist": now_ist_string(),
    })))
}

async fn api_notifications(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
    Query(q): Query<NotificationsQuery>,
) -> ApiResp {
    check_auth(&state, &headers, peer, "GET", "/api/v1/notifications", "Viewer")?;
    let rows = list_alerts(
        &state.config.db_path,
        q.unacknowledged_only.unwrap_or(false),
        q.limit.unwrap_or(50),
    )
    .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()))?;
    Ok(Json(json!({"count": rows.len(), "alerts": rows})))
}

async fn api_ack_notification(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
    Path(alert_id): Path<String>,
) -> ApiResp {
    let user = check_auth(
        &state,
        &headers,
        peer,
        "POST",
        "/api/v1/notifications/{alert_id}/ack",
        "Operator",
    )?;
    let ok = acknowledge_alert(&state.config.db_path, &alert_id, &user.username)
        .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()))?;
    let _ = state.rbac.log_audit_event(AuditEvent {
        actor: &user.username,
        role: &user.role,
        action: "ack_notification",
        resource: &alert_id,
        correlation_id: None,
        status: if ok { "ok" } else { "not_found" },
        details: None,
    });
    Ok(Json(json!({"alert_id": alert_id, "acknowledged": ok})))
}

async fn api_get_parameters(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
) -> ApiResp {
    check_auth(&state, &headers, peer, "GET", "/api/v1/parameters", "Viewer")?;
    Ok(Json(json!({"values": state.params.get_all()})))
}

#[derive(Deserialize)]
struct ParamUpdatePayload {
    group: String,
    key: String,
    value: Value,
    reason: Option<String>,
}

async fn api_set_parameter(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
    Json(payload): Json<ParamUpdatePayload>,
) -> ApiResp {
    let actor = check_auth(&state, &headers, peer, "POST", "/api/v1/parameters", "Admin")?;
    let change = state
        .params
        .set_parameter(
            &payload.group,
            &payload.key,
            payload.value,
            &actor.username,
            payload.reason.as_deref().unwrap_or("api_update"),
        )
        .map_err(|e| err_resp(StatusCode::BAD_REQUEST, &e.to_string()))?;
    let _ = state.rbac.log_audit_event(AuditEvent {
        actor: &actor.username,
        role: &actor.role,
        action: "update_parameter",
        resource: &format!("{}.{}", payload.group, payload.key),
        status: "ok",
        correlation_id: None,
        details: None,
    });
    Ok(Json(serde_json::to_value(change).unwrap_or(Value::Null)))
}

async fn api_list_backups(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
) -> ApiResp {
    check_auth(&state, &headers, peer, "GET", "/api/v1/backups", "Viewer")?;
    let rows = state.backups.list_backups(50);
    Ok(Json(json!({"count": rows.len(), "backups": rows})))
}

#[derive(Deserialize)]
struct BackupPayload {
    notes: Option<String>,
}

async fn api_create_backup(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
    body: Option<Json<BackupPayload>>,
) -> ApiResp {
    let actor = check_auth(&state, &headers, peer, "POST", "/api/v1/backups/create", "Operator")?;
    if !state.config.db_path.exists() {
        let _ = scoped_connection(&state.config.db_path, false, 5.0, initialize_schema);
    }
    let notes = body.as_ref().and_then(|b| b.notes.as_deref());
    let manifest = state
        .backups
        .create_backup(notes, 7)
        .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()))?;
    state
        .metrics
        .backup_runs_total
        .fetch_add(1, Ordering::Relaxed);
    let _ = state.rbac.log_audit_event(AuditEvent {
        actor: &actor.username,
        role: &actor.role,
        action: "create_backup",
        resource: &manifest.backup_id,
        status: "ok",
        correlation_id: None,
        details: None,
    });
    Ok(Json(serde_json::to_value(manifest).unwrap_or(Value::Null)))
}

async fn api_verify_backup(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
    Path(backup_id): Path<String>,
) -> ApiResp {
    check_auth(&state, &headers, peer, "POST", "/api/v1/backups/{backup_id}/verify", "Operator")?;
    let res = state
        .backups
        .verify_restore_integrity(&backup_id)
        .map_err(|e| err_resp(StatusCode::NOT_FOUND, &e.to_string()))?;
    Ok(Json(serde_json::to_value(res).unwrap_or(Value::Null)))
}

async fn api_forecast_live(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
) -> ApiResp {
    check_auth(&state, &headers, peer, "GET", "/api/v1/forecast/live", "Viewer")?;
    match state.try_sidecar_get_result("/forecast/live").await {
        Ok(sidecar) if sidecar.get("next_1").is_some() || sidecar.get("forecast").is_some() => {
            Ok(Json(attach_provenance(sidecar, "ml_sidecar_gpu", "python_live_trainer", true, false, None)))
        }
        Ok(_) => Ok(Json(state.compute_rust_fallback_forecast_with_reason(Some("ml_sidecar_empty_forecast")))),
        Err(reason) => Ok(Json(state.compute_rust_fallback_forecast_with_reason(Some(&reason)))),
    }
}

async fn api_live_training_status(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
) -> ApiResp {
    check_auth(&state, &headers, peer, "GET", "/api/v1/training/live/status", "Viewer")?;
    Ok(Json(json!({
        "trainer": {
            "running": state.trainer_running.load(Ordering::Relaxed),
            "control_scope": "in_memory_only",
        },
        "degraded": state.config.ml_sidecar_url.is_none(),
        "timezone": IST_DISPLAY_LABEL,
    })))
}

async fn api_live_training_start(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
) -> ApiResp {
    let actor = check_auth(&state, &headers, peer, "POST", "/api/v1/training/live/start", "Operator")?;
    state.trainer_running.store(true, Ordering::Relaxed);
    let reason = if state.config.ml_sidecar_url.is_some() {
        "sidecar_continuous_loop_not_supported"
    } else {
        "ml_sidecar_unconfigured"
    };
    let _ = state.rbac.log_audit_event(AuditEvent {
        actor: &actor.username,
        role: &actor.role,
        action: "live_training_start",
        resource: "/api/v1/training/live/start",
        status: "local_flag_only",
        correlation_id: None,
        details: None,
    });
    Ok(Json(json!({
        "started": false,
        "applied": false,
        "local_flag_updated": true,
        "degraded": true,
        "degraded_reason": reason,
        "timezone": IST_DISPLAY_LABEL,
    })))
}

async fn api_live_training_stop(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
) -> ApiResp {
    check_auth(&state, &headers, peer, "POST", "/api/v1/training/live/stop", "Operator")?;
    state.trainer_running.store(false, Ordering::Relaxed);
    let reason = if state.config.ml_sidecar_url.is_some() {
        "sidecar_continuous_loop_not_supported"
    } else {
        "ml_sidecar_unconfigured"
    };
    Ok(Json(json!({
        "stopped": false,
        "applied": false,
        "local_flag_updated": true,
        "degraded": true,
        "degraded_reason": reason,
        "timezone": IST_DISPLAY_LABEL,
    })))
}

async fn api_live_training_trigger(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
    body: Option<Json<Value>>,
) -> ApiResp {
    check_auth(&state, &headers, peer, "POST", "/api/v1/training/live/trigger", "Operator")?;
    let payload = body.map(|b| b.0).unwrap_or_else(|| json!({}));
    match state.try_sidecar_post_result("/forecast/trigger", &payload).await {
        Ok(sidecar) => Ok(Json(attach_provenance(sidecar, "ml_sidecar_gpu", "python_live_trainer", true, false, None))),
        Err(reason) => Ok(Json(state.compute_rust_fallback_forecast_with_reason(Some(&reason)))),
    }
}

async fn api_system_status(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
) -> ApiResp {
    check_auth(&state, &headers, peer, "GET", "/api/v1/system/status", "Viewer")?;
    Ok(Json(json!({
        "api": "running",
        "fetcher_running": state.fetcher_running.load(Ordering::Relaxed),
        "trainer_running": state.trainer_running.load(Ordering::Relaxed),
    })))
}

async fn api_system_stop_all(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
) -> ApiResp {
    check_auth(&state, &headers, peer, "POST", "/api/v1/system/stop-all", "Operator")?;
    state.fetcher_running.store(false, Ordering::Relaxed);
    state.trainer_running.store(false, Ordering::Relaxed);
    Ok(Json(json!({"stopped": true})))
}

fn telegram_status_json(state: &AppState) -> Value {
    let cfg = state.telegram_config.read().clone();
    json!({
        "enabled": cfg.telegram_live_enabled,
        "mode": cfg.telegram_mode,
        "channel_title": cfg.channel_title,
        "bot_handle": "@MyWinGoSniperBot",
        "timezone": IST_DISPLAY_LABEL,
        "persisted": false,
        "applied_scope": "in_memory_only",
        "degraded": true,
        "degraded_reason": "rust_server_in_memory_telegram_state",
    })
}

async fn api_telegram_status(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
) -> ApiResp {
    check_auth(&state, &headers, peer, "GET", "/api/v1/telegram/status", "Viewer")?;
    Ok(Json(telegram_status_json(&state)))
}

#[derive(Deserialize)]
struct TgTogglePayload {
    enabled: bool,
}

async fn api_telegram_toggle(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
    Json(p): Json<TgTogglePayload>,
) -> ApiResp {
    check_auth(&state, &headers, peer, "POST", "/api/v1/telegram/toggle", "Operator")?;
    {
        let mut cfg = state.telegram_config.write();
        cfg.telegram_live_enabled = p.enabled;
    }
    Ok(Json(telegram_status_json(&state)))
}

#[derive(Deserialize)]
struct TgModePayload {
    mode: String,
}

async fn api_telegram_mode(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
    Json(p): Json<TgModePayload>,
) -> ApiResp {
    check_auth(&state, &headers, peer, "POST", "/api/v1/telegram/mode", "Operator")?;
    if !matches!(p.mode.as_str(), "continuous" | "sniper_only") {
        return Err(err_resp(StatusCode::BAD_REQUEST, "mode must be continuous or sniper_only"));
    }
    {
        let mut cfg = state.telegram_config.write();
        cfg.telegram_mode = p.mode;
    }
    Ok(Json(telegram_status_json(&state)))
}

async fn api_telegram_test(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
) -> ApiResp {
    check_auth(&state, &headers, peer, "POST", "/api/v1/telegram/test", "Operator")?;
    Ok(Json(json!({
        "ok": false,
        "dispatched": false,
        "degraded": true,
        "degraded_reason": "rust_server_no_telegram_sender",
        "message": "Rust server does not dispatch live Telegram test messages directly; use Python origin or @MyWinGoSniperBot.",
    })))
}

#[derive(Deserialize)]
struct ProjectionQuery {
    limit: Option<usize>,
}

async fn api_public_projection(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
    Query(q): Query<ProjectionQuery>,
) -> ApiResp {
    check_auth(&state, &headers, peer, "GET", "/api/v1/public/projection", "Viewer")?;
    let limit = q.limit.unwrap_or(30).clamp(1, 50);
    let recs = load_records(&state.config.db_path, None, Some(limit)).unwrap_or_default();
    let forecast = state
        .latest_forecast
        .read()
        .clone()
        .unwrap_or_else(|| state.compute_rust_fallback_forecast());
    let sc = audit_records(&recs);
    let draws_json: Vec<Value> = recs
        .iter()
        .map(|r| serde_json::to_value(r).unwrap_or(Value::Null))
        .collect();
    let clock_val = serde_json::to_value(state.time_service.snapshot("yaarwin_primary")).unwrap_or(Value::Null);
    let sc_val = serde_json::to_value(sc).unwrap_or(Value::Null);
    Ok(Json(build_sanitized_public_snapshot(
        &forecast,
        &draws_json,
        &sc_val,
        &clock_val,
        limit,
    )))
}

async fn api_system_kill(
    State(state): State<Arc<AppState>>,
    peer: Option<Extension<PeerIp>>,
    headers: HeaderMap,
) -> ApiResp {
    let actor = check_auth(&state, &headers, peer, "POST", "/api/v1/system/kill", "Admin")?;
    let _ = state.rbac.log_audit_event(AuditEvent {
        actor: &actor.username,
        role: &actor.role,
        action: "system_kill",
        resource: "/api/v1/system/kill",
        status: "ok",
        correlation_id: None,
        details: None,
    });
    state.fetcher_running.store(false, Ordering::Relaxed);
    state.trainer_running.store(false, Ordering::Relaxed);
    state.shutdown_notify.notify_waiters();
    Ok(Json(json!({"killed": false, "shutdown_signaled": true})))
}
