use chrono::Utc;
use futures_util::{SinkExt, StreamExt};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Notify;
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message;

pub type WsMessageCallback = Arc<dyn Fn(Value) + Send + Sync>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WebSocketSnapshot {
    pub ws_url: Option<String>,
    pub state: String,
    pub messages_received: u64,
    pub reconnect_attempts: u64,
    pub last_error: Option<String>,
    pub last_message_utc: Option<String>,
}

pub struct WinGoWebSocketClient {
    pub ws_url: Option<String>,
    pub state: String,
    reconnect_base_s: f64,
    reconnect_max_s: f64,
    snapshot: Arc<RwLock<WebSocketSnapshot>>,
    on_message: Option<WsMessageCallback>,
    stop_notify: Arc<Notify>,
}

impl WinGoWebSocketClient {
    pub fn new(ws_url: Option<String>) -> Self {
        let clean = ws_url.map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
        let init_state: String = if clean.is_some() { "stopped" } else { "unconfigured" }.into();
        let snap = WebSocketSnapshot {
            ws_url: clean.clone(),
            state: init_state.clone(),
            messages_received: 0,
            reconnect_attempts: 0,
            last_error: None,
            last_message_utc: None,
        };
        Self {
            ws_url: clean,
            state: init_state,
            reconnect_base_s: 2.0,
            reconnect_max_s: 30.0,
            snapshot: Arc::new(RwLock::new(snap)),
            on_message: None,
            stop_notify: Arc::new(Notify::new()),
        }
    }

    pub fn with_reconnect_bounds(mut self, base_s: f64, max_s: f64) -> Self {
        self.reconnect_base_s = base_s.max(0.05);
        self.reconnect_max_s = max_s.max(self.reconnect_base_s);
        self
    }

    pub fn with_on_message(mut self, cb: WsMessageCallback) -> Self {
        self.on_message = Some(cb);
        self
    }

    pub fn set_on_message(&mut self, cb: Option<WsMessageCallback>) {
        self.on_message = cb;
    }

    pub fn status_snapshot(&self) -> WebSocketSnapshot {
        self.snapshot.read().clone()
    }

    fn set_state_str(&mut self, next: &str) {
        self.state = next.to_string();
        self.snapshot.write().state = self.state.clone();
    }

    pub fn start(&mut self) -> bool {
        let Some(target) = self.ws_url.clone() else {
            self.set_state_str("polling_fallback");
            return false;
        };
        if !(target.starts_with("wss://") || target.starts_with("ws://")) {
            self.set_state_str("invalid_url");
            return false;
        }
        self.set_state_str("connecting");
        let notify = Arc::clone(&self.stop_notify);
        let shared = Arc::clone(&self.snapshot);
        let cb = self.on_message.clone();
        let base_s = self.reconnect_base_s;
        let max_s = self.reconnect_max_s;

        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                run_ws_loop(target, notify, shared, cb, base_s, max_s).await;
            });
            return true;
        }
        false
    }

    pub fn stop(&mut self) {
        self.stop_notify.notify_waiters();
        if self.ws_url.is_some() {
            self.set_state_str("stopped");
        }
    }
}

async fn run_ws_loop(
    target: String,
    stop_notify: Arc<Notify>,
    shared: Arc<RwLock<WebSocketSnapshot>>,
    on_message: Option<WsMessageCallback>,
    reconnect_base_s: f64,
    reconnect_max_s: f64,
) {
    let mut delay_s = reconnect_base_s;
    loop {
        if shared.read().state == "stopped" {
            break;
        }
        let conn_fut = tokio::time::timeout(Duration::from_secs(10), connect_async(&target));
        let stream_res = tokio::select! {
            _ = stop_notify.notified() => break,
            r = conn_fut => r,
        };

        match stream_res {
            Ok(Ok((mut ws_stream, _))) => {
                {
                    let mut guard = shared.write();
                    guard.state = "connected".into();
                    guard.last_error = None;
                }
                delay_s = reconnect_base_s;

                loop {
                    let next_msg = tokio::select! {
                        _ = stop_notify.notified() => {
                            let _ = ws_stream.close(None).await;
                            shared.write().state = "stopped".into();
                            return;
                        }
                        m = ws_stream.next() => m,
                    };
                    match next_msg {
                        Some(Ok(Message::Text(txt))) => {
                            handle_raw_payload(txt.as_str(), &shared, &on_message);
                        }
                        Some(Ok(Message::Binary(bin))) => {
                            if let Ok(txt) = std::str::from_utf8(&bin) {
                                handle_raw_payload(txt, &shared, &on_message);
                            }
                        }
                        Some(Ok(Message::Ping(payload))) => {
                            let _ = ws_stream.send(Message::Pong(payload)).await;
                        }
                        Some(Ok(Message::Pong(_))) | Some(Ok(Message::Frame(_))) => {}
                        Some(Ok(Message::Close(_))) | None => break,
                        Some(Err(e)) => {
                            let mut err = e.to_string();
                            err.truncate(300);
                            shared.write().last_error = Some(err);
                            break;
                        }
                    }
                }
            }
            Ok(Err(e)) => {
                let mut err = e.to_string();
                err.truncate(300);
                shared.write().last_error = Some(err);
            }
            Err(_) => {
                shared.write().last_error = Some("WebSocket handshake timed out".into());
            }
        }

        {
            let mut guard = shared.write();
            if guard.state == "stopped" {
                break;
            }
            guard.reconnect_attempts += 1;
            guard.state = "reconnecting".into();
        }
        tokio::select! {
            _ = stop_notify.notified() => {
                shared.write().state = "stopped".into();
                break;
            }
            _ = tokio::time::sleep(Duration::from_secs_f64(delay_s)) => {}
        }
        delay_s = (delay_s * 2.0).min(reconnect_max_s);
    }
}

fn handle_raw_payload(
    raw: &str,
    shared: &Arc<RwLock<WebSocketSnapshot>>,
    on_message: &Option<WsMessageCallback>,
) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return;
    }
    if let Ok(parsed) = serde_json::from_str::<Value>(trimmed)
        && parsed.is_object()
    {
        {
            let mut guard = shared.write();
            guard.messages_received += 1;
            guard.last_message_utc = Some(Utc::now().to_rfc3339());
        }
        if let Some(cb) = on_message {
            cb(parsed);
        }
    }
}
