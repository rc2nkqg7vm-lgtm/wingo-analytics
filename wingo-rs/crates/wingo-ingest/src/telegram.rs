use crate::IngestError;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::time::Duration;

pub fn escape_markdown(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if matches!(ch, '\\' | '`' | '*' | '_' | '[' | ']' | '(' | ')') {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

pub fn is_chat_authorized(chat_id: &str, allow_raw: &str) -> bool {
    let trimmed = allow_raw.trim();
    if trimmed.is_empty() {
        return true;
    }
    trimmed
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .any(|id| id == chat_id.trim())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlertConfig {
    pub telegram_live_enabled: bool,
    pub telegram_mode: String,
    pub muted_chats: BTreeSet<String>,
    pub channel_title: String,
}

impl Default for AlertConfig {
    fn default() -> Self {
        Self {
            telegram_live_enabled: true,
            telegram_mode: "continuous".into(),
            muted_chats: BTreeSet::new(),
            channel_title: "WinGo Live Signals".into(),
        }
    }
}

pub struct AlertDispatcher {
    pub config_path: PathBuf,
    pub bot_token: String,
    pub chat_id: String,
    pub config: AlertConfig,
    http: reqwest::Client,
}

impl AlertDispatcher {
    pub fn new(config_path: PathBuf, bot_token: String, chat_id: String) -> Result<Self, IngestError> {
        let mut config = AlertConfig::default();
        if config_path.exists()
            && let Ok(raw) = std::fs::read_to_string(&config_path)
            && let Ok(parsed) = serde_json::from_str::<AlertConfig>(&raw)
        {
            config = parsed;
        }
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(5))
            .build()?;
        Ok(Self {
            config_path,
            bot_token,
            chat_id,
            config,
            http,
        })
    }

    pub fn save(&self) -> Result<(), IngestError> {
        if let Some(parent) = self.config_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let data = serde_json::to_string_pretty(&self.config)
            .map_err(|e| IngestError::Validation(e.to_string()))?;
        std::fs::write(&self.config_path, data)?;
        Ok(())
    }

    pub async fn send_message(&self, text: &str) -> Result<(), IngestError> {
        if !self.config.telegram_live_enabled
            || self.bot_token.trim().is_empty()
            || self.chat_id.trim().is_empty()
            || self.config.muted_chats.contains(&self.chat_id)
        {
            return Ok(());
        }
        let url = format!("https://api.telegram.org/bot{}/sendMessage", self.bot_token);
        self.http
            .post(url)
            .json(&json!({
                "chat_id": self.chat_id,
                "text": text,
                "parse_mode": "Markdown",
            }))
            .send()
            .await?
            .error_for_status()?;
        Ok(())
    }
}
