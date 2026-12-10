# WinGo Analytics — Database Schema (`wingo.duckdb`)

DuckDB file: `data/database/wingo.duckdb` (overridable via `WINGO_DB_PATH`).

## DDL, Connections & Repository Modules
- `database/schema.py` — `initialize_schema`, `_migrate_legacy_tables`, `_table_exists`, `_table_columns`, and idempotent secondary indexes (`idx_records_import_id`, `idx_revisions_incoming`, `idx_revisions_existing`, `idx_users_rbac_token_hash`, `idx_alert_history_dedup`).
- `database/connection.py` — `get_db_path`, `scoped_connection`, `ipc_lock`, `checkpoint_db`, `get_channel_watermarks`, `get_db_watermark`, `invalidate_db_watermark`, and `read_snapshot_manifest`. Honor `WINGO_DB_PATH` consistently and acquire `ipc_lock` before read-only-to-read-write configuration fallback reconnects.
- `database/repository.py` — Batch upserts (`save_records`, vectorized `save_round_telemetry` via DuckDB staged DataFrame), channel-scoped reads, LIKE-escaped search (`search_records`), conflict revision logging (`load_revisions` returning full `existing_*`/`incoming_*` fields), gap detection (`get_period_gaps`), and atomic Parquet mirror exports.

## Schema Metadata (`dataset_meta`)
- `schema_version`: `2.0.0`
- `mlops_schema_version`: `3.0.0`
- `tx_seq`: monotonic write sequence counter updated safely on mutations.

## Active Tables (15 Tables + Legacy Archive)

1. `records` (`channel_id`, `period` PK, `event_time_utc`, `number`, `big_small`, `colors`, `import_id`, `imported_at`)
2. `raw_imports` (`import_id`, `imported_at`, `filename`, `row_index`, `period`, `number`, `big_small`, `colors`, `raw_json`, `channel_id`)
3. `import_batches` (`import_id` PK, `filename`, `imported_at`, `rows_total`, `rows_valid`, `rows_excluded`, `source_type`, `channel_id`, `payload_sha256`)
4. `record_revisions` (`revision_id`, `channel_id`, `period`, `existing_number`, `incoming_number`, `existing_big_small`, `incoming_big_small`, `existing_colors`, `incoming_colors`, `existing_import_id`, `incoming_import_id`, `conflict_type`, `detected_at`, `existing_event_time_utc`, `incoming_event_time_utc`)
5. `round_telemetry` (`period`, `type_id`, `premium`, `service_time`, `raw_json`, `captured_at`, `provider_event_time_utc`, `receipt_time_utc`, `source_id`)
6. `dataset_meta` (`key`, `value`)
7. `model_registry` (`model_id`, `family`, `architecture`, `version`, `code_hash`, `dataset_hash`, `hyperparameters_json`, `training_window_start`, `training_window_end`, `device_executed`, `checkpoint_path`, `is_champion`, `stage`, `metrics_json`, `calibration_method`, `created_at`)
8. `experiments` (`experiment_id`, `study_name`, `model_family`, `search_method`, `dataset_hash`, `trial_number`, `hyperparameters_json`, `objective_name`, `objective_value`, `metrics_json`, `device_executed`, `duration_ms`, `status`, `created_at`)
9. `evaluation_ledger` (`eval_id`, `model_id`, `model_family`, `dataset_hash`, `channel_id`, `split_start_period`, `split_end_period`, `train_n`, `eval_n`, `accuracy`, `precision_val`, `recall_val`, `f1_val`, `brier_score`, `log_loss_val`, `ece`, `ci_low`, `ci_high`, `n_eff`, `passed_gate`, `gate_reason`, `device_executed`, `calibration_method`, `created_at`)
10. `parameter_history` (`change_id`, `param_group`, `param_key`, `old_value_json`, `new_value_json`, `actor`, `reason`, `requires_retrain`, `changed_at`)
11. `source_registry` (`source_id`, `label`, `source_type`, `priority`, `channel_id`, `endpoint_url`, `enabled`, `state`, `last_latency_ms`, `reliability_score`, `updated_at`)
12. `audit_events` (`event_id`, `actor`, `role`, `action`, `resource`, `correlation_id`, `status`, `details_json`, `created_at`)
13. `backup_history` (`backup_id`, `backup_path`, `sha256_manifest`, `duckdb_size_bytes`, `records_count`, `verified_restore`, `created_at`, `notes`)
14. `alert_history` (`alert_id`, `severity`, `category`, `title`, `message`, `dedup_key`, `escalation_level`, `acknowledged`, `acknowledged_by`, `created_at`, `acknowledged_at`)
15. `users_rbac` (`username`, `role`, `password_hash`, `api_token_hash`, `enabled`, `created_at`, `updated_at`)

Legacy migrations rename pre-V2 `predictions_log` non-destructively to `_archived_legacy_predictions_log` and derive `big_small` automatically when migrating v1 `records` schemas lacking that column.
