use std::sync::Arc;
use tokio::sync::Notify;
use tokio_tungstenite::connect_async;

pub struct WinGoWebSocketClient {
    pub ws_url: Option<String>,
    pub state: String,
    stop_notify: Arc<Notify>,
}

impl WinGoWebSocketClient {
    pub fn new(ws_url: Option<String>) -> Self {
        let clean = ws_url.map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
        let state = if clean.is_some() { "stopped" } else { "unconfigured" }.into();
        Self {
            ws_url: clean,
            state,
            stop_notify: Arc::new(Notify::new()),
        }
    }

    pub fn start(&mut self) -> bool {
        let Some(ref url) = self.ws_url else {
            self.state = "polling_fallback".into();
            return false;
        };
        if !(url.starts_with("wss://") || url.starts_with("ws://")) {
            self.state = "invalid_url".into();
            return false;
        }
        self.state = "connecting".into();
        let target = url.clone();
        let notify = Arc::clone(&self.stop_notify);
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                let _ = tokio::select! {
                    _ = notify.notified() => Ok::<_, ()>(()),
                    res = connect_async(&target) => {
                        let _ = res;
                        Ok(())
                    }
                };
            });
            return true;
        }
        false
    }

    pub fn stop(&mut self) {
        self.stop_notify.notify_waiters();
        if self.ws_url.is_some() {
            self.state = "stopped".into();
        }
    }
}
