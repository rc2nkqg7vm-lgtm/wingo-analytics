use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("validation error: {0}")]
    Validation(String),
    #[error("ingest limit exceeded: {0}")]
    LimitExceeded(String),
    #[error("parse error: {0}")]
    Parse(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DrawSize {
    Big,
    Small,
}

impl DrawSize {
    pub fn as_str(self) -> &'static str {
        match self {
            DrawSize::Big => "Big",
            DrawSize::Small => "Small",
        }
    }

    pub fn from_digit(digit: u8) -> Self {
        if digit >= 5 { DrawSize::Big } else { DrawSize::Small }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DrawColor {
    Red,
    Green,
    RedViolet,
    GreenViolet,
}

impl DrawColor {
    pub fn as_str(self) -> &'static str {
        match self {
            DrawColor::Red => "Red",
            DrawColor::Green => "Green",
            DrawColor::RedViolet => "Red|Violet",
            DrawColor::GreenViolet => "Green|Violet",
        }
    }

    pub fn from_digit(digit: u8) -> Self {
        match digit {
            0 => DrawColor::RedViolet,
            5 => DrawColor::GreenViolet,
            2 | 4 | 6 | 8 => DrawColor::Red,
            _ => DrawColor::Green,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanonicalRecord {
    pub channel_id: String,
    pub period: String,
    pub event_time_utc: Option<DateTime<Utc>>,
    pub number: u8,
    pub big_small: String,
    pub colors: String,
    pub import_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IngestIssue {
    pub row: usize,
    pub period: String,
    pub severity: String,
    pub issue: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IngestResult {
    pub records: Vec<CanonicalRecord>,
    pub issues: Vec<IngestIssue>,
    pub exact_duplicates: usize,
    pub conflict_duplicates: usize,
}
