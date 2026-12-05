# Backup, Checksums & Disaster Recovery (`BackupDRManager`)

## Backup & DR Modules
### `operations/backup_dr.py` (262 lines)
- Class `BackupDRManager` (L30): `__init__`, `create_backup`, `_resolve_snapshot_dir`, `verify_restore_integrity`, `restore_backup`, `list_backups`
- Top-level functions: `_sha256_file` (L22)

## Lossless Baseline & Checkpoints
- **Preserved Stage 2 Baseline:** `backups/stage2_baseline_20261112_020708/` remains untouched on disk.
- `BackupDRManager` creates atomic DuckDB backups + SHA-256 checksum manifests, logs records in `backup_history`, verifies SHA-256 hashes prior to restore, and writes immutable events into `audit_events`.
