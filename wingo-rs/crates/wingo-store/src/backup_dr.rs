use crate::connection::{ipc_lock, scoped_connection, StoreError};
use crate::schema::{initialize_schema, table_exists};
use chrono::Utc;
use duckdb::{params, Connection};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use tempfile::TempDir;
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackupFileEntry {
    pub relpath: String,
    pub size_bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackupManifest {
    pub backup_id: String,
    pub created_at_utc: String,
    pub source_db_path: String,
    pub duckdb_size_bytes: u64,
    pub records_count: usize,
    pub files: Vec<BackupFileEntry>,
    pub sha256_manifest: String,
    pub notes: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyRestoreResult {
    pub verified: bool,
    pub backup_id: String,
    pub files_verified: usize,
    pub expected_records_count: usize,
    pub restored_records_count: usize,
    pub sha256_manifest: String,
    pub mismatches: Vec<String>,
}

fn sha256_file(path: &Path) -> Result<String, StoreError> {
    let mut f = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65_536];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn compute_canonical_manifest_sha(
    backup_id: &str,
    records_count: usize,
    files: &[BackupFileEntry],
) -> String {
    let files_val: Vec<Value> = files
        .iter()
        .map(|f| {
            json!({
                "relpath": f.relpath,
                "sha256": f.sha256,
                "size_bytes": f.size_bytes,
            })
        })
        .collect();
    let canon = json!({
        "backup_id": backup_id,
        "files": files_val,
        "records_count": records_count,
    });
    let raw = serde_json::to_string(&canon).unwrap_or_default();
    hex::encode(Sha256::digest(raw.as_bytes()))
}

pub struct BackupDRManager {
    pub db_path: PathBuf,
    pub backup_root: PathBuf,
}

impl BackupDRManager {
    pub fn new(db_path: PathBuf, backup_root: Option<PathBuf>) -> Self {
        let root = backup_root.unwrap_or_else(|| {
            db_path
                .parent()
                .and_then(Path::parent)
                .unwrap_or_else(|| Path::new("data"))
                .join("backups")
                .join("dr_snapshots")
        });
        Self {
            db_path,
            backup_root: root,
        }
    }

    pub fn create_backup(
        &self,
        notes: Option<&str>,
        max_snapshots: usize,
    ) -> Result<BackupManifest, StoreError> {
        if !self.db_path.exists() {
            return Err(StoreError::NotFound(format!(
                "DuckDB file does not exist: {}",
                self.db_path.display()
            )));
        }
        fs::create_dir_all(&self.backup_root)?;

        let ts = Utc::now().format("%Y%m%d_%H%M%S");
        let backup_id = format!("bkp_{ts}_{}", &Uuid::new_v4().simple().to_string()[..6]);
        let snap_dir = self.backup_root.join(&backup_id);
        fs::create_dir_all(&snap_dir)?;

        let db_name = self
            .db_path
            .file_name()
            .ok_or_else(|| StoreError::Validation("Invalid db_path filename".into()))?;
        let dest_db = snap_dir.join(db_name);

        let records_count = ipc_lock(&self.db_path, 8.0, || {
            let cnt = scoped_connection(&self.db_path, false, 8.0, |conn| {
                conn.execute_batch("CHECKPOINT;")?;
                if !table_exists(conn, "records")? {
                    return Ok(0usize);
                }
                let cnt: i64 = conn.query_row("SELECT COUNT(*) FROM records", [], |r| r.get(0))?;
                Ok(cnt.max(0) as usize)
            })?;
            fs::copy(&self.db_path, &dest_db)?;
            Ok(cnt)
        })?;
        let db_size = fs::metadata(&dest_db)?.len();
        let files_meta = vec![BackupFileEntry {
            relpath: db_name.to_string_lossy().to_string(),
            size_bytes: db_size,
            sha256: sha256_file(&dest_db)?,
        }];

        let sha256_manifest =
            compute_canonical_manifest_sha(&backup_id, records_count, &files_meta);
        let manifest = BackupManifest {
            backup_id: backup_id.clone(),
            created_at_utc: Utc::now().to_rfc3339(),
            source_db_path: self.db_path.to_string_lossy().to_string(),
            duckdb_size_bytes: db_size,
            records_count,
            files: files_meta,
            sha256_manifest: sha256_manifest.clone(),
            notes: notes.map(str::to_string),
        };
        let manifest_json = serde_json::to_string_pretty(&manifest)
            .map_err(|e| StoreError::Integrity(e.to_string()))?;
        fs::write(snap_dir.join("manifest.json"), manifest_json)?;

        scoped_connection(&self.db_path, false, 8.0, |conn| {
            initialize_schema(conn)?;
            conn.execute(
                "INSERT INTO backup_history (
                    backup_id, backup_path, sha256_manifest, duckdb_size_bytes,
                    records_count, verified_restore, notes
                 ) VALUES (?, ?, ?, ?, ?, FALSE, ?)",
                params![
                    &backup_id,
                    snap_dir.to_string_lossy().to_string(),
                    &sha256_manifest,
                    db_size as i64,
                    records_count as i64,
                    notes.unwrap_or("")
                ],
            )?;
            Ok(())
        })?;

        if max_snapshots > 0 {
            let _ = self.prune_old_backups(max_snapshots);
        }

        Ok(manifest)
    }

    fn resolve_snapshot_dir(&self, backup_id: &str) -> Result<PathBuf, StoreError> {
        let root_resolved = fs::canonicalize(&self.backup_root)?;
        let raw = backup_id.trim();
        if raw.is_empty() || raw.contains("..") || raw.contains('/') || raw.contains('\\') {
            return Err(StoreError::NotFound(format!(
                "Invalid backup snapshot identifier: '{backup_id}'"
            )));
        }
        let cand = self.backup_root.join(raw);
        let resolved = fs::canonicalize(&cand).map_err(|_| {
            StoreError::NotFound(format!("Backup snapshot not found: '{backup_id}'"))
        })?;
        if resolved == root_resolved || !resolved.starts_with(&root_resolved) || !resolved.is_dir()
        {
            return Err(StoreError::NotFound(format!(
                "Backup snapshot outside root: '{backup_id}'"
            )));
        }
        Ok(resolved)
    }

    pub fn verify_restore_integrity(
        &self,
        backup_id: &str,
    ) -> Result<VerifyRestoreResult, StoreError> {
        let snap_dir = self.resolve_snapshot_dir(backup_id)?;
        let manifest_path = snap_dir.join("manifest.json");
        let manifest_raw = fs::read_to_string(&manifest_path)?;
        let manifest: BackupManifest = serde_json::from_str(&manifest_raw)
            .map_err(|e| StoreError::Integrity(format!("Invalid manifest JSON: {e}")))?;

        let mut mismatches = Vec::new();
        let expected_sha = compute_canonical_manifest_sha(
            &manifest.backup_id,
            manifest.records_count,
            &manifest.files,
        );
        if expected_sha != manifest.sha256_manifest {
            mismatches.push("sha256_manifest_mismatch".into());
        }

        for entry in &manifest.files {
            if entry.relpath.is_empty() || entry.relpath.contains("..") {
                mismatches.push(format!("invalid_relpath:{}", entry.relpath));
                continue;
            }
            let target = snap_dir.join(&entry.relpath);
            let Ok(canon_target) = fs::canonicalize(&target) else {
                mismatches.push(format!("missing:{}", entry.relpath));
                continue;
            };
            if !canon_target.starts_with(&snap_dir) {
                mismatches.push(format!("path_escape:{}", entry.relpath));
                continue;
            }
            if sha256_file(&canon_target)? != entry.sha256 {
                mismatches.push(format!("sha_mismatch:{}", entry.relpath));
            }
        }

        if !mismatches.is_empty() {
            return Ok(VerifyRestoreResult {
                verified: false,
                backup_id: manifest.backup_id,
                files_verified: manifest.files.len(),
                expected_records_count: manifest.records_count,
                restored_records_count: 0,
                sha256_manifest: manifest.sha256_manifest,
                mismatches,
            });
        }

        let db_filename = Path::new(&manifest.source_db_path)
            .file_name()
            .ok_or_else(|| StoreError::Integrity("Manifest missing source db filename".into()))?;
        let snap_db = snap_dir.join(db_filename);
        if !snap_db.exists() {
            return Err(StoreError::NotFound(format!(
                "Missing snapshot DB '{}'",
                snap_db.display()
            )));
        }

        let drill_dir = TempDir::new()?;
        let drill_db = drill_dir.path().join(db_filename);
        fs::copy(&snap_db, &drill_db)?;

        let restored_count = {
            let conn = Connection::open(&drill_db)?;
            if table_exists(&conn, "records")? {
                let cnt: i64 = conn.query_row("SELECT COUNT(*) FROM records", [], |r| r.get(0))?;
                cnt.max(0) as usize
            } else {
                0
            }
        };

        let verified = mismatches.is_empty() && restored_count == manifest.records_count;
        if verified && self.db_path.exists() {
            let _ = scoped_connection(&self.db_path, false, 5.0, |conn| {
                conn.execute(
                    "UPDATE backup_history SET verified_restore = TRUE WHERE backup_id = ?",
                    [&manifest.backup_id],
                )?;
                Ok(())
            });
        }

        Ok(VerifyRestoreResult {
            verified,
            backup_id: manifest.backup_id,
            files_verified: manifest.files.len(),
            expected_records_count: manifest.records_count,
            restored_records_count: restored_count,
            sha256_manifest: manifest.sha256_manifest,
            mismatches,
        })
    }

    pub fn restore_backup(&self, backup_id: &str, confirm_restore: bool) -> Result<usize, StoreError> {
        if !confirm_restore {
            return Err(StoreError::Permission(
                "Explicit confirm_restore=true is required to overwrite the live database.".into(),
            ));
        }
        let check = self.verify_restore_integrity(backup_id)?;
        if !check.verified {
            return Err(StoreError::Integrity(format!(
                "Backup failed pre-restore integrity drill: {:?}",
                check.mismatches
            )));
        }

        let snap_dir = self.resolve_snapshot_dir(backup_id)?;
        let manifest: BackupManifest =
            serde_json::from_str(&fs::read_to_string(snap_dir.join("manifest.json"))?)
                .map_err(|e| StoreError::Integrity(e.to_string()))?;
        let db_filename = Path::new(&manifest.source_db_path)
            .file_name()
            .ok_or_else(|| StoreError::Integrity("Manifest missing db filename".into()))?;
        let snap_db = snap_dir.join(db_filename);

        struct TempFileGuard(PathBuf);
        impl Drop for TempFileGuard {
            fn drop(&mut self) {
                if self.0.exists() {
                    let _ = fs::remove_file(&self.0);
                }
            }
        }

        let tmp_target = self.db_path.with_extension("duckdb.restoring");
        fs::copy(&snap_db, &tmp_target)?;
        let _tmp_guard = TempFileGuard(tmp_target.clone());

        if self.db_path.exists()
            && self
                .create_backup(
                    Some(&format!("pre_restore_safety_before_{}", check.backup_id)),
                    0,
                )
                .is_err()
        {
            fs::create_dir_all(&self.backup_root)?;
            let _ = fs::copy(
                &self.db_path,
                self.backup_root
                    .join(format!("corrupt_pre_restore_{}.duckdb.bak", check.backup_id)),
            );
        }

        ipc_lock(&self.db_path, 8.0, || {
            fs::rename(&tmp_target, &self.db_path)?;
            let wal_name = format!(
                "{}.wal",
                self.db_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("wingo.duckdb")
            );
            let wal_path = self.db_path.with_file_name(wal_name);
            if wal_path.exists() {
                let _ = fs::remove_file(wal_path);
            }
            Ok(())
        })?;

        Ok(check.restored_records_count)
    }

    pub fn list_backups(&self, limit: usize) -> Vec<BackupManifest> {
        let mut out = Vec::new();
        let Ok(entries) = fs::read_dir(&self.backup_root) else {
            return out;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir()
                && p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.starts_with("bkp_"))
            {
                let mp = p.join("manifest.json");
                if let Ok(raw) = fs::read_to_string(mp)
                    && let Ok(m) = serde_json::from_str::<BackupManifest>(&raw)
                {
                    out.push(m);
                }
            }
        }
        out.sort_by(|a, b| b.created_at_utc.cmp(&a.created_at_utc));
        out.truncate(limit);
        out
    }

    pub fn prune_old_backups(&self, keep_count: usize) -> Result<Vec<String>, StoreError> {
        if !self.backup_root.exists() {
            return Ok(Vec::new());
        }
        let mut pruned = Vec::new();
        let mut valid_dirs: Vec<(std::time::SystemTime, PathBuf)> = Vec::new();
        for entry in fs::read_dir(&self.backup_root)? {
            let entry = entry?;
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().to_string();
            if !path.is_dir() || !name.starts_with("bkp_") {
                continue;
            }
            if !path.join("manifest.json").exists() {
                let _ = fs::remove_dir_all(&path);
                pruned.push(name);
            } else {
                let mtime = entry
                    .metadata()
                    .and_then(|m| m.modified())
                    .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
                valid_dirs.push((mtime, path));
            }
        }
        valid_dirs.sort_by_key(|a| std::cmp::Reverse(a.0));
        for (_, stale) in valid_dirs.into_iter().skip(keep_count) {
            if fs::remove_dir_all(&stale).is_ok()
                && let Some(n) = stale.file_name().and_then(|s| s.to_str())
            {
                pruned.push(n.to_string());
            }
        }
        Ok(pruned)
    }
}
