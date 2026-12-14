use duckdb::{AccessMode, Config, Connection};
use fs2::FileExt;
use once_cell_or_std::LockMap;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum StoreError {
    #[error("database error: {0}")]
    DuckDb(#[from] duckdb::Error),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("validation error: {0}")]
    Validation(String),
    #[error("not found: {0}")]
    NotFound(String),
    #[error("permission denied: {0}")]
    Permission(String),
    #[error("integrity error: {0}")]
    Integrity(String),
}

mod once_cell_or_std {
    use parking_lot::{Mutex, ReentrantMutex};
    use std::collections::HashMap;
    use std::sync::{Arc, OnceLock};

    pub struct LockMap {
        inner: OnceLock<Mutex<HashMap<String, Arc<ReentrantMutex<()>>>>>,
    }

    impl LockMap {
        pub const fn new() -> Self {
            Self {
                inner: OnceLock::new(),
            }
        }

        pub fn get(&self, key: &str) -> Arc<ReentrantMutex<()>> {
            let map = self.inner.get_or_init(|| Mutex::new(HashMap::new()));
            let mut guard = map.lock();
            guard
                .entry(key.to_string())
                .or_insert_with(|| Arc::new(ReentrantMutex::new(())))
                .clone()
        }
    }
}

static IN_PROC_LOCKS: LockMap = LockMap::new();

thread_local! {
    static HELD_IPC_LOCKS: RefCell<HashMap<String, usize>> = RefCell::new(HashMap::new());
}

pub fn get_db_path() -> PathBuf {
    if let Ok(raw) = std::env::var("WINGO_DB_PATH") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    PathBuf::from("data/database/wingo.duckdb")
}

pub fn is_duckdb_lock_message(msg: &str) -> bool {
    let low = msg.to_ascii_lowercase();
    low.contains("being used by another process")
        || low.contains("cannot open file")
        || low.contains("could not set lock on file")
        || low.contains("conflicting lock is held")
        || low.contains("database is locked")
        || low.contains("can't open a connection")
        || low.contains("different configuration")
}

struct IpcLockGuard {
    key: String,
    locked_file: Option<std::fs::File>,
}

impl Drop for IpcLockGuard {
    fn drop(&mut self) {
        HELD_IPC_LOCKS.with(|h| {
            let mut map = h.borrow_mut();
            if let Some(cnt) = map.get_mut(&self.key) {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0 {
                    map.remove(&self.key);
                }
            }
        });
        if let Some(file) = self.locked_file.take() {
            let _ = file.unlock();
        }
    }
}

fn canonical_lock_path(db_path: &Path) -> std::io::Result<PathBuf> {
    let abs = if db_path.is_absolute() {
        db_path.to_path_buf()
    } else {
        std::env::current_dir()?.join(db_path)
    };
    let file_name = abs
        .file_name()
        .map(|s| format!("{}.ipc_lock", s.to_string_lossy()))
        .unwrap_or_else(|| "wingo.duckdb.ipc_lock".into());
    if let Some(parent) = abs.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
        let canon_parent = std::fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
        return Ok(canon_parent.join(file_name));
    }
    Ok(abs.with_file_name(file_name))
}

pub fn ipc_lock<F, T>(db_path: &Path, timeout_secs: f64, f: F) -> Result<T, StoreError>
where
    F: FnOnce() -> Result<T, StoreError>,
{
    if db_path == Path::new(":memory:") {
        return f();
    }
    let lock_path = canonical_lock_path(db_path)?;

    let key = lock_path.to_string_lossy().to_string();
    let proc_lock = IN_PROC_LOCKS.get(&key);
    let _proc_guard = proc_lock.lock();

    let depth = HELD_IPC_LOCKS.with(|h| *h.borrow().get(&key).unwrap_or(&0));
    let mut locked_file = None;
    if depth == 0 {
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)?;
        let deadline = Instant::now() + Duration::from_secs_f64(timeout_secs.max(0.05));
        loop {
            match file.try_lock_exclusive() {
                Ok(()) => {
                    locked_file = Some(file);
                    break;
                }
                Err(e) if Instant::now() < deadline => {
                    let _ = e;
                    thread::sleep(Duration::from_millis(30));
                }
                Err(e) => {
                    return Err(StoreError::Io(std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        format!(
                            "Timed out acquiring DuckDB IPC lock '{}': {e}",
                            lock_path.display()
                        ),
                    )));
                }
            }
        }
    }

    HELD_IPC_LOCKS.with(|h| {
        *h.borrow_mut().entry(key.clone()).or_insert(0) += 1;
    });
    let _ipc_guard = IpcLockGuard { key, locked_file };

    f()
}

fn open_duckdb_with_retry(
    db_path: &Path,
    read_only: bool,
    timeout_secs: f64,
) -> Result<Connection, StoreError> {
    if !read_only
        && db_path != Path::new(":memory:")
        && let Some(parent) = db_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let deadline = Instant::now() + Duration::from_secs_f64(timeout_secs.max(0.1));
    let mut delay_ms = 40u64;
    loop {
        let attempt = if db_path == Path::new(":memory:") {
            Connection::open_in_memory()
        } else if read_only {
            let cfg = Config::default().access_mode(AccessMode::ReadOnly)?;
            Connection::open_with_flags(db_path, cfg)
        } else {
            Connection::open(db_path)
        };
        match attempt {
            Ok(conn) => return Ok(conn),
            Err(err) => {
                let msg = err.to_string();
                if (read_only && msg.to_ascii_lowercase().contains("different configuration"))
                    || !is_duckdb_lock_message(&msg)
                    || Instant::now() >= deadline
                {
                    return Err(StoreError::DuckDb(err));
                }
                thread::sleep(Duration::from_millis(delay_ms));
                delay_ms = ((delay_ms as f64 * 1.45) as u64).min(250);
            }
        }
    }
}

pub fn scoped_connection<F, T>(
    db_path: &Path,
    read_only: bool,
    timeout_secs: f64,
    f: F,
) -> Result<T, StoreError>
where
    F: FnOnce(&Connection) -> Result<T, StoreError>,
{
    let is_mem = db_path == Path::new(":memory:");
    if read_only && !is_mem && !db_path.exists() {
        return Err(StoreError::NotFound(format!(
            "DuckDB file does not exist: {}",
            db_path.display()
        )));
    }
    if is_mem {
        let conn = open_duckdb_with_retry(db_path, false, timeout_secs)?;
        return f(&conn);
    }

    if read_only {
        match open_duckdb_with_retry(db_path, true, timeout_secs) {
            Ok(conn) => return f(&conn),
            Err(StoreError::DuckDb(err))
                if err
                    .to_string()
                    .to_ascii_lowercase()
                    .contains("different configuration") => {}
            Err(e) => return Err(e),
        }
    }

    ipc_lock(db_path, timeout_secs, || {
        let conn = open_duckdb_with_retry(db_path, false, timeout_secs)?;
        f(&conn)
    })
}

pub fn checkpoint_db(db_path: &Path) -> Result<(), StoreError> {
    if !db_path.exists() || db_path == Path::new(":memory:") {
        return Ok(());
    }
    scoped_connection(db_path, false, 8.0, |conn| {
        conn.execute_batch("CHECKPOINT;")?;
        Ok(())
    })
}
