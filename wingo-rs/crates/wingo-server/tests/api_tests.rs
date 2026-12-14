use axum::body::Body;
use axum::http::{Method, Request, StatusCode};
use serde_json::{json, Value};
use tempfile::TempDir;
use tower::ServiceExt;
use wingo_core::types::{CanonicalRecord, DrawColor, DrawSize};
use wingo_server::{build_router, AppState, ServerConfig};
use wingo_store::auth::RBACManager;
use wingo_store::repository::upsert_canonical_records;

async fn json_body(resp: axum::response::Response) -> Value {
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    serde_json::from_slice(&bytes).unwrap_or(Value::Null)
}

fn seed_db(dir: &TempDir) -> (std::path::PathBuf, String, String, String) {
    let db_path = dir.path().join("api_test.duckdb");
    let mut recs = Vec::new();
    for i in 0..40 {
        let d = ((i * 3 + 1) % 10) as u8;
        recs.push(CanonicalRecord {
            channel_id: "wingo_30s".into(),
            period: format!("2026121510005{:04}", 100 + i),
            event_time_utc: None,
            number: d,
            big_small: DrawSize::from_digit(d).as_str().into(),
            colors: DrawColor::from_digit(d).as_str().into(),
            import_id: Some("seed".into()),
        });
    }
    upsert_canonical_records(&db_path, &recs, "yaarwin_api", None).unwrap();

    let rbac = RBACManager::new(db_path.clone());
    let (_, viewer_tok) = rbac.create_or_update_user("v1", "Viewer", None, None).unwrap();
    let (_, op_tok) = rbac.create_or_update_user("o1", "Operator", None, None).unwrap();
    let (_, adm_tok) = rbac.create_or_update_user("a1", "Admin", None, None).unwrap();
    (db_path, viewer_tok, op_tok, adm_tok)
}

#[tokio::test]
async fn tunnel_secret_rate_limit_and_security_headers() {
    let dir = TempDir::new().unwrap();
    let (db_path, viewer_tok, _, _) = seed_db(&dir);
    let app = build_router(AppState::new(ServerConfig {
        db_path,
        tunnel_secret: "shared-secret-xyz".into(),
        trust_cf_headers: true,
        hardened_mode: true,
        rate_limit_per_min: 2,
        ml_sidecar_url: None,
    }));

    // Proxy header without matching tunnel secret -> 403
    let r_bad = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/feed")
                .header("CF-Connecting-IP", "203.0.113.10")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_bad.status(), StatusCode::FORBIDDEN);
    assert_eq!(r_bad.headers().get("X-Frame-Options").unwrap(), "DENY");
    assert_eq!(r_bad.headers().get("X-Content-Type-Options").unwrap(), "nosniff");

    // 2 allowed requests for IP 203.0.113.10, 3rd hits 429; meanwhile 203.0.113.11 stays 200
    for _ in 0..2 {
        let r = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/v1/feed")
                    .header("CF-Connecting-IP", "203.0.113.10")
                    .header("X-WinGo-Tunnel-Secret", "shared-secret-xyz")
                    .header("Authorization", format!("Bearer {viewer_tok}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::OK);
    }

    let r_429 = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/feed")
                .header("CF-Connecting-IP", "203.0.113.10")
                .header("X-WinGo-Tunnel-Secret", "shared-secret-xyz")
                .header("Authorization", format!("Bearer {viewer_tok}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_429.status(), StatusCode::TOO_MANY_REQUESTS);

    let r_other_ip = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/feed")
                .header("CF-Connecting-IP", "203.0.113.11")
                .header("X-WinGo-Tunnel-Secret", "shared-secret-xyz")
                .header("Authorization", format!("Bearer {viewer_tok}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_other_ip.status(), StatusCode::OK);
}

#[tokio::test]
async fn rbac_enforcement_and_all_44_routes_registered() {
    let dir = TempDir::new().unwrap();
    let (db_path, viewer_tok, op_tok, adm_tok) = seed_db(&dir);
    let app = build_router(AppState::new(ServerConfig {
        db_path,
        tunnel_secret: String::new(),
        trust_cf_headers: false,
        hardened_mode: true,
        rate_limit_per_min: 500,
        ml_sidecar_url: None,
    }));

    // Viewer cannot call Admin POST /api/v1/parameters
    let r_v = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/v1/parameters")
                .header("Content-Type", "application/json")
                .header("X-API-Key", &viewer_tok)
                .body(Body::from(
                    json!({"group":"ingestion","key":"poll_interval_s","value":20}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_v.status(), StatusCode::FORBIDDEN);

    // Admin succeeds
    let r_a = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/v1/parameters")
                .header("Content-Type", "application/json")
                .header("X-API-Key", &adm_tok)
                .body(Body::from(
                    json!({"group":"ingestion","key":"poll_interval_s","value":20}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_a.status(), StatusCode::OK);

    // Verify GET routes including Markov fallback /api/v1/forecast/live & /api/v1/public/projection
    for path in [
        "/health",
        "/health/live",
        "/health/ready",
        "/metrics",
        "/api/v1/feed",
        "/api/v1/sources",
        "/api/v1/time",
        "/api/v1/records",
        "/api/v1/analysis/statistical",
        "/api/v1/models/families",
        "/api/v1/models",
        "/api/v1/gpu/status",
        "/api/v1/training/jobs",
        "/api/v1/evaluation/ledger",
        "/api/v1/experiments",
        "/api/v1/watchdog",
        "/api/v1/notifications",
        "/api/v1/parameters",
        "/api/v1/backups",
        "/api/v1/forecast/live",
        "/api/v1/training/live/status",
        "/api/v1/system/status",
        "/api/v1/telegram/status",
        "/api/v1/public/projection",
    ] {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(path)
                    .header("X-API-Key", &viewer_tok)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "GET {path} failed");
        if path == "/api/v1/forecast/live" {
            let body = json_body(resp).await;
            assert_eq!(body["timezone"], json!("IST (UTC+05:30)"));
            assert!(body["next_1"]["predicted_digit"].is_number());
        } else if path == "/api/v1/public/projection" {
            let body = json_body(resp).await;
            assert_eq!(body["schema_version"], json!(1));
            assert!(body["next_1_summary"]["predicted_size"].is_string());
        } else if path == "/api/v1/analysis/statistical" {
            let body = json_body(resp).await;
            assert_eq!(body["status"], json!("completed"));
        }
    }

    // Operator POST routes
    for (method, path, body) in [
        (Method::POST, "/api/v1/ingestion/start", None),
        (Method::POST, "/api/v1/ingestion/pause", None),
        (Method::POST, "/api/v1/ingestion/resume", None),
        (Method::POST, "/api/v1/ingestion/reconnect", None),
        (Method::POST, "/api/v1/ingestion/sync-now", None),
        (Method::POST, "/api/v1/ingestion/stop", None),
        (Method::POST, "/api/v1/models/benchmark", Some(json!({"window":"all"}))),
        (Method::POST, "/api/v1/training/live/start", Some(json!({"gpu_mode":"default"}))),
        (Method::POST, "/api/v1/training/live/trigger", Some(json!({"gpu_mode":"default"}))),
        (Method::POST, "/api/v1/training/live/stop", None),
        (Method::POST, "/api/v1/telegram/toggle", Some(json!({"enabled":true}))),
        (Method::POST, "/api/v1/telegram/mode", Some(json!({"mode":"continuous"}))),
        (Method::POST, "/api/v1/telegram/test", None),
        (Method::POST, "/api/v1/backups/create", Some(json!({"notes":"test"}))),
        (Method::POST, "/api/v1/system/stop-all", None),
    ] {
        let mut builder = Request::builder()
            .method(method)
            .uri(path)
            .header("X-API-Key", &op_tok);
        let req_body = if let Some(v) = body {
            builder = builder.header("Content-Type", "application/json");
            Body::from(v.to_string())
        } else {
            Body::empty()
        };
        let resp = app.clone().oneshot(builder.body(req_body).unwrap()).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "POST {path} failed");
    }

    // Admin kill switch route responds OK (without terminating unit test process)
    let r_kill = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/v1/system/kill")
                .header("X-API-Key", &adm_tok)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_kill.status(), StatusCode::OK);
}

#[tokio::test]
async fn non_loopback_peer_and_proxied_metrics_require_auth() {
    let dir = TempDir::new().unwrap();
    let (db_path, viewer_tok, _, _) = seed_db(&dir);
    let app = build_router(AppState::new(ServerConfig {
        db_path,
        tunnel_secret: String::new(),
        trust_cf_headers: true,
        hardened_mode: false,
        rate_limit_per_min: 100,
        ml_sidecar_url: None,
    }));

    // Non-loopback peer IP must not receive local admin bypass even when hardened_mode == false
    let r_remote = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/parameters")
                .extension(axum::extract::ConnectInfo(std::net::SocketAddr::from((
                    [203, 0, 113, 50],
                    4567,
                ))))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_remote.status(), StatusCode::UNAUTHORIZED);

    // Proxied /metrics requires auth even when hardened_mode == false
    let r_metrics_unauth = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .header("CF-Connecting-IP", "203.0.113.50")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_metrics_unauth.status(), StatusCode::UNAUTHORIZED);

    let r_metrics_ok = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .header("CF-Connecting-IP", "203.0.113.50")
                .header("X-API-Key", &viewer_tok)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_metrics_ok.status(), StatusCode::OK);

    let r_health = app
        .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(r_health.status(), StatusCode::OK);
    let hb = json_body(r_health).await;
    assert_eq!(hb["database_ok"], json!(true));
}
