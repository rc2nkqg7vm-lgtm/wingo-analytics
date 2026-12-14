pub mod clock;
pub mod edge_publisher;
pub mod queue;
pub mod sources;
pub mod telegram;
pub mod ws_client;
pub mod yaarwin;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum IngestError {
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("http error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("validation error: {0}")]
    Validation(String),
    #[error("store error: {0}")]
    Store(#[from] wingo_store::connection::StoreError),
}
