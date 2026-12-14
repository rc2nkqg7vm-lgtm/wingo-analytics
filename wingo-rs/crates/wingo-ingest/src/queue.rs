use crate::IngestError;
use parking_lot::Mutex;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueuedEnvelope {
    pub queue_id: String,
    pub source_id: String,
    pub channel_id: String,
    pub correlation_id: String,
    pub created_at_epoch: f64,
    pub attempts: i64,
    pub payload: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnqueueResult {
    pub accepted: bool,
    pub queue_id: Option<String>,
    pub evicted_count: usize,
    pub depth: usize,
    pub reason: Option<String>,
}

struct PoisonRow {
    queue_id: String,
    source_id: String,
    channel_id: String,
    correlation_id: String,
    created_at_epoch: f64,
    attempts: i64,
    last_error: Option<String>,
    payload_json: String,
}

fn epoch_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub struct PersistentBoundedQueue {
    pub db_path: PathBuf,
    max_items: usize,
    max_age_seconds: f64,
    overflow_policy: String,
    lock: Mutex<()>,
}

impl PersistentBoundedQueue {
    pub fn new(
        db_path: PathBuf,
        max_items: usize,
        max_age_seconds: f64,
        overflow_policy: &str,
    ) -> Result<Self, IngestError> {
        if !matches!(overflow_policy, "drop_oldest" | "reject_new") {
            return Err(IngestError::Validation(
                "overflow_policy must be 'drop_oldest' or 'reject_new'".into(),
            ));
        }
        if let Some(parent) = db_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let q = Self {
            db_path,
            max_items: max_items.max(1),
            max_age_seconds: max_age_seconds.max(1.0),
            overflow_policy: overflow_policy.to_string(),
            lock: Mutex::new(()),
        };
        q.init_db()?;
        Ok(q)
    }

    fn connect(&self) -> Result<Connection, IngestError> {
        let conn = Connection::open(&self.db_path)?;
        conn.execute_batch("PRAGMA busy_timeout=5000; PRAGMA synchronous=NORMAL;")?;
        Ok(conn)
    }

    fn init_db(&self) -> Result<(), IngestError> {
        let _guard = self.lock.lock();
        let conn = self.connect()?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             CREATE TABLE IF NOT EXISTS queue_items (
                 seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                 queue_id TEXT UNIQUE NOT NULL,
                 source_id TEXT NOT NULL,
                 channel_id TEXT NOT NULL,
                 correlation_id TEXT NOT NULL,
                 created_at_epoch REAL NOT NULL,
                 lease_until_epoch REAL NOT NULL DEFAULT 0.0,
                 attempts INTEGER NOT NULL DEFAULT 0,
                 last_error TEXT,
                 payload_json TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_queue_ready ON queue_items(lease_until_epoch, seq_id);
             CREATE TABLE IF NOT EXISTS dead_letter_items (
                 queue_id TEXT PRIMARY KEY,
                 source_id TEXT NOT NULL,
                 channel_id TEXT NOT NULL,
                 correlation_id TEXT NOT NULL,
                 created_at_epoch REAL NOT NULL,
                 failed_at_epoch REAL NOT NULL,
                 attempts INTEGER NOT NULL,
                 last_error TEXT,
                 payload_json TEXT NOT NULL
             );",
        )?;
        Ok(())
    }

    fn prune_expired_locked(conn: &Connection, now_epoch: f64, max_age_s: f64) -> Result<(), IngestError> {
        let cutoff = now_epoch - max_age_s;
        conn.execute(
            "DELETE FROM queue_items WHERE created_at_epoch < ?",
            [cutoff],
        )?;
        Ok(())
    }

    pub fn enqueue(
        &self,
        payload: &Value,
        source_id: &str,
        channel_id: &str,
    ) -> Result<EnqueueResult, IngestError> {
        let _guard = self.lock.lock();
        let now_epoch = epoch_now();
        let qid = Uuid::new_v4().simple().to_string();
        let cid = qid[..12].to_string();
        let encoded = serde_json::to_string(payload)
            .map_err(|e| IngestError::Validation(format!("Invalid JSON payload: {e}")))?;

        let mut conn = self.connect()?;
        let tx = conn.transaction()?;
        Self::prune_expired_locked(&tx, now_epoch, self.max_age_seconds)?;

        let depth: i64 = tx.query_row("SELECT COUNT(*) FROM queue_items", [], |r| r.get(0))?;
        let depth_u = depth.max(0) as usize;
        let mut evicted = 0usize;

        if depth_u >= self.max_items {
            if self.overflow_policy == "reject_new" {
                tx.rollback()?;
                return Ok(EnqueueResult {
                    accepted: false,
                    queue_id: None,
                    evicted_count: 0,
                    depth: depth_u,
                    reason: Some(format!(
                        "Queue full ({depth_u}/{}) under policy reject_new",
                        self.max_items
                    )),
                });
            }
            let excess = ((depth_u - self.max_items) + 1) as i64;
            evicted = tx.execute(
                "DELETE FROM queue_items
                 WHERE seq_id IN (SELECT seq_id FROM queue_items ORDER BY seq_id ASC LIMIT ?)",
                [excess],
            )?;
        }

        tx.execute(
            "INSERT INTO queue_items (queue_id, source_id, channel_id, correlation_id, created_at_epoch, lease_until_epoch, attempts, payload_json)
             VALUES (?, ?, ?, ?, ?, 0.0, 0, ?)",
            params![&qid, source_id, channel_id, &cid, now_epoch, &encoded],
        )?;
        let new_depth: i64 = tx.query_row("SELECT COUNT(*) FROM queue_items", [], |r| r.get(0))?;
        tx.commit()?;

        Ok(EnqueueResult {
            accepted: true,
            queue_id: Some(qid),
            evicted_count: evicted,
            depth: new_depth.max(0) as usize,
            reason: if evicted > 0 { Some("dropped_oldest".into()) } else { None },
        })
    }

    pub fn dequeue_batch(
        &self,
        limit: usize,
        lease_seconds: f64,
    ) -> Result<Vec<QueuedEnvelope>, IngestError> {
        let _guard = self.lock.lock();
        let now_epoch = epoch_now();
        let lease_until = now_epoch + lease_seconds.max(1.0);
        let take = limit.max(1) as i64;
        let max_poison_attempts = 10i64;

        let mut conn = self.connect()?;
        let tx = conn.transaction()?;
        Self::prune_expired_locked(&tx, now_epoch, self.max_age_seconds)?;

        // Move poison pills to dead_letter_items
        {
            let mut stmt = tx.prepare(
                "SELECT queue_id, source_id, channel_id, correlation_id, created_at_epoch, attempts, last_error, payload_json
                 FROM queue_items WHERE lease_until_epoch <= ? AND attempts >= ?",
            )?;
            let poison: Vec<PoisonRow> = stmt
                .query_map(params![now_epoch, max_poison_attempts], |r| {
                    Ok(PoisonRow {
                        queue_id: r.get(0)?,
                        source_id: r.get(1)?,
                        channel_id: r.get(2)?,
                        correlation_id: r.get(3)?,
                        created_at_epoch: r.get(4)?,
                        attempts: r.get(5)?,
                        last_error: r.get(6)?,
                        payload_json: r.get(7)?,
                    })
                })?
                .collect::<Result<Vec<_>, _>>()?;

            for p in poison {
                tx.execute(
                    "INSERT OR REPLACE INTO dead_letter_items (
                        queue_id, source_id, channel_id, correlation_id, created_at_epoch, failed_at_epoch, attempts, last_error, payload_json
                     ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    params![
                        &p.queue_id,
                        &p.source_id,
                        &p.channel_id,
                        &p.correlation_id,
                        p.created_at_epoch,
                        now_epoch,
                        p.attempts,
                        p.last_error.unwrap_or_else(|| "max_lease_attempts_exceeded".into()),
                        &p.payload_json
                    ],
                )?;
                tx.execute("DELETE FROM queue_items WHERE queue_id = ?", [&p.queue_id])?;
            }
        }

        let rows: Vec<(String, String, String, String, f64, i64, String)> = {
            let mut stmt = tx.prepare(
                "SELECT queue_id, source_id, channel_id, correlation_id, created_at_epoch, attempts, payload_json
                 FROM queue_items WHERE lease_until_epoch <= ? ORDER BY seq_id ASC LIMIT ?",
            )?;
            stmt.query_map(params![now_epoch, take], |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    r.get(3)?,
                    r.get(4)?,
                    r.get(5)?,
                    r.get(6)?,
                ))
            })?
            .collect::<Result<Vec<_>, _>>()?
        };

        if rows.is_empty() {
            tx.commit()?;
            return Ok(Vec::new());
        }

        for chunk in rows.chunks(400) {
            let placeholders: String = (0..chunk.len()).map(|_| "?").collect::<Vec<_>>().join(",");
            let sql = format!(
                "UPDATE queue_items SET lease_until_epoch = ?, attempts = attempts + 1 WHERE queue_id IN ({placeholders})"
            );
            let mut sql_params: Vec<rusqlite::types::Value> =
                vec![rusqlite::types::Value::Real(lease_until)];
            for r in chunk {
                sql_params.push(rusqlite::types::Value::Text(r.0.clone()));
            }
            tx.execute(&sql, rusqlite::params_from_iter(sql_params))?;
        }
        tx.commit()?;

        let mut out = Vec::with_capacity(rows.len());
        for (qid, src, ch, cid, created_at, attempts, pjson) in rows {
            if let Ok(payload) = serde_json::from_str::<Value>(&pjson) {
                out.push(QueuedEnvelope {
                    queue_id: qid,
                    source_id: src,
                    channel_id: ch,
                    correlation_id: cid,
                    created_at_epoch: created_at,
                    attempts: attempts + 1,
                    payload,
                });
            }
        }
        Ok(out)
    }

    pub fn ack(&self, queue_ids: &[String]) -> Result<usize, IngestError> {
        if queue_ids.is_empty() {
            return Ok(0);
        }
        let _guard = self.lock.lock();
        let mut conn = self.connect()?;
        let tx = conn.transaction()?;
        let mut removed = 0usize;
        for chunk in queue_ids.chunks(400) {
            let placeholders: String = (0..chunk.len()).map(|_| "?").collect::<Vec<_>>().join(",");
            let sql = format!("DELETE FROM queue_items WHERE queue_id IN ({placeholders})");
            removed += tx.execute(&sql, rusqlite::params_from_iter(chunk.iter()))?;
        }
        tx.commit()?;
        Ok(removed)
    }

    pub fn nack(&self, queue_id: &str, error: &str, max_retries: i64) -> Result<(), IngestError> {
        let _guard = self.lock.lock();
        let mut conn = self.connect()?;
        let tx = conn.transaction()?;
        let row: Option<(String, String, String, f64, i64, String)> = tx
            .query_row(
                "SELECT source_id, channel_id, correlation_id, created_at_epoch, attempts, payload_json
                 FROM queue_items WHERE queue_id = ?",
                [queue_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?)),
            )
            .ok();
        if let Some((src, ch, cid, created_at, attempts, pjson)) = row {
            if attempts >= max_retries {
                tx.execute(
                    "INSERT OR REPLACE INTO dead_letter_items (
                        queue_id, source_id, channel_id, correlation_id, created_at_epoch, failed_at_epoch, attempts, last_error, payload_json
                     ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    params![queue_id, src, ch, cid, created_at, epoch_now(), attempts, error, pjson],
                )?;
                tx.execute("DELETE FROM queue_items WHERE queue_id = ?", [queue_id])?;
            } else {
                tx.execute(
                    "UPDATE queue_items SET lease_until_epoch = 0.0, last_error = ? WHERE queue_id = ?",
                    params![error, queue_id],
                )?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    pub fn depth(&self) -> Result<usize, IngestError> {
        let _guard = self.lock.lock();
        let conn = self.connect()?;
        let cnt: i64 = conn.query_row("SELECT COUNT(*) FROM queue_items", [], |r| r.get(0))?;
        Ok(cnt.max(0) as usize)
    }

    pub fn dead_letter_depth(&self) -> Result<usize, IngestError> {
        let _guard = self.lock.lock();
        let conn = self.connect()?;
        let cnt: i64 = conn.query_row("SELECT COUNT(*) FROM dead_letter_items", [], |r| r.get(0))?;
        Ok(cnt.max(0) as usize)
    }
}
