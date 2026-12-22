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
            assert_eq!(body["provenance"]["degraded"], json!(true));
            assert_eq!(body["provenance"]["source"], json!("rust_cpu_fallback"));
            assert!(body["predictions"].is_array());
            assert!(body["regime_info"]["regime"].is_string());
            assert!(body["circuit_breaker"]["is_tripped"].is_boolean());
            assert!(body["sniper_optimization"]["status"].is_string());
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
        if path == "/api/v1/training/live/start" {
            let b = json_body(resp).await;
            assert_eq!(b["applied"], json!(false));
            assert_eq!(b["degraded"], json!(true));
        } else if path == "/api/v1/telegram/test" {
            let b = json_body(resp).await;
            assert_eq!(b["ok"], json!(false));
            assert_eq!(b["dispatched"], json!(false));
            assert_eq!(b["degraded"], json!(true));
        }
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

    // Missing ConnectInfo must fail closed (401), never grant implicit loopback Admin
    let r_missing_peer = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/parameters")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_missing_peer.status(), StatusCode::UNAUTHORIZED);

    // Cross-origin CSRF attempts against loopback mutating routes must be rejected (403)
    let r_csrf_origin = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/v1/system/stop-all")
                .extension(axum::extract::ConnectInfo(std::net::SocketAddr::from((
                    [127, 0, 0, 1],
                    4567,
                ))))
                .header("Origin", "https://evil.example")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_csrf_origin.status(), StatusCode::FORBIDDEN);

    let r_csrf_sec_fetch = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/v1/system/kill")
                .extension(axum::extract::ConnectInfo(std::net::SocketAddr::from((
                    [127, 0, 0, 1],
                    4567,
                ))))
                .header("Sec-Fetch-Site", "cross-site")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_csrf_sec_fetch.status(), StatusCode::FORBIDDEN);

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

#[tokio::test]
async fn ledger_experiments_and_notifications_read_real_duckdb_rows() {
    let dir = TempDir::new().unwrap();
    let (db_path, viewer_tok, op_tok, _) = seed_db(&dir);
    wingo_store::connection::scoped_connection(&db_path, false, 5.0, |conn| {
        wingo_store::schema::initialize_schema(conn)?;
        conn.execute(
            "INSERT INTO evaluation_ledger (eval_id, model_family, accuracy, brier_score, passed_gate)
             VALUES ('ev_api_1', 'markov', 0.58, 0.22, TRUE)",
            [],
        )?;
        conn.execute(
            "INSERT INTO experiments (experiment_id, study_name, model_family, search_method, trial_number, objective_name, objective_value)
             VALUES ('exp_api_1', 'hpo_1', 'markov', 'grid', 2, 'brier', 0.22)",
            [],
        )?;
        conn.execute(
            "INSERT INTO alert_history (alert_id, severity, category, title, message, dedup_key)
             VALUES ('alt_api_1', 'warning', 'breaker', 'Trip', 'Loss streak >= 4', 'brk:trip')",
            [],
        )?;
        Ok(())
    })
    .unwrap();

    let app = build_router(AppState::new(ServerConfig {
        db_path,
        tunnel_secret: String::new(),
        trust_cf_headers: false,
        hardened_mode: true,
        rate_limit_per_min: 100,
        ml_sidecar_url: None,
    }));

    let r_eval = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/evaluation/ledger?family=markov")
                .header("X-API-Key", &viewer_tok)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_eval.status(), StatusCode::OK);
    let eval_b = json_body(r_eval).await;
    assert_eq!(eval_b["count"], json!(1));
    assert_eq!(eval_b["entries"][0]["eval_id"], json!("ev_api_1"));

    let r_exp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/experiments?study_name=hpo_1")
                .header("X-API-Key", &viewer_tok)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_exp.status(), StatusCode::OK);
    let exp_b = json_body(r_exp).await;
    assert_eq!(exp_b["count"], json!(1));
    assert_eq!(exp_b["experiments"][0]["experiment_id"], json!("exp_api_1"));

    let r_alerts = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/notifications?unacknowledged_only=true")
                .header("X-API-Key", &viewer_tok)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_alerts.status(), StatusCode::OK);
    let al_b = json_body(r_alerts).await;
    assert_eq!(al_b["count"], json!(1));
    assert_eq!(al_b["alerts"][0]["alert_id"], json!("alt_api_1"));

    let r_ack = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/v1/notifications/alt_api_1/ack")
                .header("X-API-Key", &op_tok)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_ack.status(), StatusCode::OK);
    assert_eq!(json_body(r_ack).await["acknowledged"], json!(true));

    let r_alerts_after = app
        .oneshot(
            Request::builder()
                .uri("/api/v1/notifications?unacknowledged_only=true")
                .header("X-API-Key", &viewer_tok)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(json_body(r_alerts_after).await["count"], json!(0));
}
