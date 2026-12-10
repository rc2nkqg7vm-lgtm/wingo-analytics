# Backup, Checksums & Disaster Recovery (`BackupDRManager`)

## Backup & DR Modules
- `operations/backup_dr.py` — `BackupDRManager` (`create_backup`, `verify_restore_integrity`, `restore_backup`, `list_backups`, `prune_old_backups`, `_resolve_snapshot_dir`) and `_sha256_file`.
- `operations/supervisor.py` — `WinGoSupervisor.maybe_run_scheduled_backup` triggers automatic 24-hour checksummed snapshots with retention pruning (`keep_count=7` default) and sandbox restore checks (`manifest.json` presence verified before calculating snapshot age).

## Recovery Behavior & Invariants
- **Atomic Snapshot Manifests:** `create_backup()` flushes DuckDB WAL via `checkpoint_db()`, copies DuckDB and Parquet files, writes SHA-256 digests to `manifest.json`, and logs metadata into `backup_history`.
- **Sandbox Restore Verification:** `verify_restore_integrity()` restores snapshots into a temporary directory, verifies every file digest against `manifest.json`, opens DuckDB read-only, and confirms row count parity before updating `verified_restore`.
- **Corrupt-Live-DB Restore Safety:** `restore_backup(..., confirm_restore=True)` attempts a pre-restore safety snapshot first; if the live DB file is corrupted and cannot be opened by DuckDB, it copies the raw file to `corrupt_pre_restore_<id>.duckdb.bak` and proceeds with atomic file replacement under `ipc_lock` so recovery is never blocked by corruption.
- **Preserved Stage 2 Baseline:** `backups/stage2_baseline_20261112_020708/` remains preserved on disk.
