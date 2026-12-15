use chrono::{TimeZone, Utc};
use serde_json::json;
use tempfile::TempDir;
use wingo_ingest::clock::{format_ist_timestamp, parse_yaarwin_service_time_utc, TimeService};
use wingo_ingest::edge_publisher::{
    build_sanitized_public_snapshot, sign_edge_payload, verify_edge_signature, EdgeSnapshotPublisher,
};
use wingo_ingest::queue::PersistentBoundedQueue;
use wingo_ingest::sources::{MultiSourceIngestionManager, SourceDescriptor};
use wingo_ingest::telegram::{escape_markdown, is_chat_authorized};
use wingo_ingest::ws_client::WinGoWebSocketClient;
use wingo_ingest::yaarwin::sign_yaarwin_payload;

#[test]
fn clock_ist_and_yaarwin_signature_parity() {
    let dt = Utc.with_ymd_and_hms(2026, 12, 15, 0, 0, 0).unwrap();
    assert_eq!(format_ist_timestamp(dt), "2026-12-15 05:30:00 IST");

    let parsed = parse_yaarwin_service_time_utc("2026-12-15 05:30:00").unwrap();
    assert_eq!(parsed, dt);

    let ts = TimeService::new(5000.0);
    ts.record_sample("yaarwin", dt, 42.0);
    let snap = ts.snapshot("yaarwin");
    assert!(snap.synchronized);
    assert_eq!(snap.samples_collected, 1);

    let mut map = serde_json::Map::new();
    map.insert("typeId".into(), json!(30));
    map.insert("pageNo".into(), json!(1));
    map.insert("timestamp".into(), json!(123456));
    map.insert("signature".into(), json!("ignored"));
    map.insert("emptyField".into(), json!(""));
    let sig = sign_yaarwin_payload(&map);
    // md5('{"pageNo":1,"typeId":30}') uppercase
    assert_eq!(sig.len(), 32);
    assert!(sig.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_lowercase()));
}

#[test]
fn sources_failover_ws_fallback_and_empty_none() {
    let bad = SourceDescriptor {
        source_id: "bad".into(),
        label: "bad".into(),
        source_type: "http".into(),
        priority: 1,
        channel_id: "wingo_30s".into(),
        endpoint_url: Some("https://example.com".into()),
        ws_url: None,
        type_id: 30,
        verify_tls: false,
        enabled: true,
        role: "primary".into(),
    };
    assert!(MultiSourceIngestionManager::new(vec![bad], 3, 45.0).is_err());

    let s1 = SourceDescriptor {
        source_id: "primary".into(),
        label: "Primary".into(),
        source_type: "yaarwin".into(),
        priority: 1,
        channel_id: "wingo_30s".into(),
        endpoint_url: Some("https://api.yaarwapi62in.com".into()),
        ws_url: None,
        type_id: 30,
        verify_tls: true,
        enabled: true,
        role: "primary".into(),
    };
    let s2 = SourceDescriptor {
        source_id: "secondary".into(),
        label: "Secondary".into(),
        source_type: "yaarwin".into(),
        priority: 2,
        channel_id: "wingo_30s".into(),
        endpoint_url: Some("https://api.yaarwapi62in.com".into()),
        ws_url: None,
        type_id: 30,
        verify_tls: true,
        enabled: true,
        role: "secondary".into(),
    };
    let mgr = MultiSourceIngestionManager::new(vec![s1, s2], 2, 45.0).unwrap();
    assert_eq!(mgr.get_active_source().unwrap().source_id, "primary");
    mgr.record_failure("primary", "timeout");
    mgr.record_failure("primary", "timeout");
    assert_eq!(mgr.get_active_source().unwrap().source_id, "secondary");

    assert!(mgr.set_source_enabled("primary", false));
    assert!(mgr.set_source_enabled("secondary", false));
    assert!(mgr.get_active_source().is_none());

    let mut ws = WinGoWebSocketClient::new(None);
    assert!(!ws.start());
    assert_eq!(ws.state, "polling_fallback");
}

#[test]
fn sqlite_wal_queue_backpressure_chunks_and_dlq() {
    let dir = TempDir::new().unwrap();
    let q_path = dir.path().join("q.sqlite");
    let q = PersistentBoundedQueue::new(q_path, 3, 3600.0, "drop_oldest").unwrap();

    for i in 0..5 {
        let r = q.enqueue(&json!({"n": i}), "src", "wingo_30s").unwrap();
        assert!(r.accepted);
    }
    assert_eq!(q.depth().unwrap(), 3);

    let batch = q.dequeue_batch(10, 30.0).unwrap();
    assert_eq!(batch.len(), 3);
    assert_eq!(batch[0].payload["n"], json!(2));

    let ids: Vec<String> = batch.iter().map(|e| e.queue_id.clone()).collect();
    q.nack(&ids[0], "transient", 1).unwrap();
    assert_eq!(q.dead_letter_depth().unwrap(), 1);
    assert_eq!(q.ack(&ids[1..]).unwrap(), 2);
    assert_eq!(q.depth().unwrap(), 0);
}

#[test]
fn edge_hmac_vector_sanitization_and_telegram_escaping() {
    let body = br#"{"schema_version":1}"#;
    let (ts_s, hdr) = sign_edge_payload(body, "super-secret", Some(1_700_000_000)).unwrap();
    assert_eq!(ts_s, "1700000000");
    assert!(hdr.starts_with("t=1700000000,v1="));
    assert!(verify_edge_signature(body, "super-secret", &hdr, 60.0, Some(1_700_000_010.0)));
    assert!(!verify_edge_signature(body, "super-secret", &hdr, 60.0, Some(1_700_000_120.0)));
    assert!(!verify_edge_signature(body, "super-secret", "t=NaN,v1=abc", 60.0, Some(1_700_000_010.0)));
    assert!(EdgeSnapshotPublisher::new("http://169.254.169.254/latest".into(), "sec".into()).is_err());

    let snap = build_sanitized_public_snapshot(
        &json!({
            "forecast": {
                "next_1": {
                    "period": "20261215100050001",
                    "predicted_size": "Big",
                    "predicted_color": "Green",
                    "confidence_tier": "A+ Tier",
                    "top3_digits": [{"digit": 7, "prob": 0.2}]
                }
            },
            "sniper_pareto_gate": {"conviction_tier": "A+ Tier"},
            "secret_model_weights": [1, 2, 3]
        }),
        &[json!({"period": "20261215100050000", "number": 7, "colors": "Green"})],
        &json!({"total_audited": 100, "size_accuracy_pct": 54.2}),
        &json!({"synchronized": true, "offset_ms": 12.0, "period": "20261215100050001", "countdown_s": 12}),
        30,
    );
    assert!(snap.get("secret_model_weights").is_none());
    assert_eq!(snap["next_1_summary"]["conviction_tier"], json!("SNIPER"));
    assert_eq!(snap["recent_draws"][0]["color"], json!("Green"));
    assert_eq!(snap["clock"]["synced"], json!(true));
    assert_eq!(snap["clock"]["countdown_s"], json!(12));

    assert_eq!(escape_markdown("a*b_c`d[e](f)"), r"a\*b\_c\`d\[e\]\(f\)");
    assert!(is_chat_authorized("12345", "12345,67890"));
    assert!(!is_chat_authorized("99999", "12345,67890"));
    assert!(is_chat_authorized("99999", ""));
}

#[tokio::test]
async fn websocket_streams_json_frames_and_stops_cleanly() {
    use futures_util::SinkExt;
    use std::sync::{Arc, Mutex};
    use tokio_tungstenite::tungstenite::Message;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let server_task = tokio::spawn(async move {
        if let Ok((stream, _)) = listener.accept().await
            && let Ok(mut ws) = tokio_tungstenite::accept_async(stream).await
        {
            let _ = ws
                .send(Message::Text(r#"{"issueNumber":"20261215100050099","number":"7"}"#.into()))
                .await;
            tokio::time::sleep(std::time::Duration::from_millis(250)).await;
            let _ = ws.close(None).await;
        }
    });

    let received = Arc::new(Mutex::new(Vec::new()));
    let rx_clone = Arc::clone(&received);
    let mut client = WinGoWebSocketClient::new(Some(format!("ws://{addr}/stream")))
        .with_reconnect_bounds(0.05, 0.2)
        .with_on_message(Arc::new(move |val| {
            rx_clone.lock().unwrap().push(val);
        }));
    assert!(client.start());

    for _ in 0..40 {
        if client.status_snapshot().messages_received >= 1 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    }

    let snap = client.status_snapshot();
    assert_eq!(snap.messages_received, 1);
    assert_eq!(received.lock().unwrap()[0]["number"], json!("7"));
    client.stop();
    assert_eq!(client.status_snapshot().state, "stopped");
    let _ = server_task.await;
}
