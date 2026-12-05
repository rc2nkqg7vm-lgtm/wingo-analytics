# WinGo Analytics — Database Schema (`wingo.duckdb`)

DuckDB file: `data/database/wingo.duckdb` (connected read-only during inspection).

## Schema Metadata (`dataset_meta`)

| Key | Value |
|---|---|
| `mlops_schema_version` | `3.0.0` |
| `schema_version` | `2.0.0` |
| `tx_seq` | `4` |

## DDL & Migration Layer
### `database/schema.py` (409 lines)
- Top-level functions: `_table_exists` (L259), `_table_columns` (L267), `_migrate_legacy_tables` (L274), `initialize_schema` (L376)
### `database/connection.py` (377 lines)
- Top-level functions: `is_duckdb_lock_error` (L38), `_acquire_ipc_lock` (L51), `_release_ipc_lock` (L92), `_resolve_target_path` (L115), `_connect_with_retry` (L125), `_held_locks_map` (L151), `ipc_lock` (L160), `scoped_connection` (L189), `get_db_path` (L213), `get_live_parquet_path` (L218), `get_snapshot_manifest_path` (L226), `read_snapshot_manifest` (L234), `invalidate_db_watermark` (L247), `_fetch_per_channel_watermarks` (L254), `_build_watermark_signature` (L284), `get_channel_watermarks` (L294), `get_db_watermark` (L343)
### `database/repository.py` (1074 lines)
- Top-level functions: `_table_exists` (L42), `_table_columns` (L55), `_file_sha256` (L62), `compute_dataframe_sha256` (L70), `get_tx_seq` (L78), `_bump_tx_seq` (L91), `_order_records_df` (L102), `save_import_batch` (L120), `save_raw_rows` (L151), `_normalize_ts_value` (L210), `_ts_equal` (L219), `save_records` (L229), `list_channels` (L453), `load_all_records` (L471), `load_records_by_source` (L488), `load_records_by_import_batch` (L543), `get_import_history` (L557), `load_revisions` (L569), `get_record_count` (L592), `delete_import` (L607)

## Active Tables (15 tables)

### `alert_history` (live rows: `0`)

| Column | DuckDB Type |
|---|---|
| `alert_id` | `VARCHAR` |
| `severity` | `VARCHAR` |
| `category` | `VARCHAR` |
| `title` | `VARCHAR` |
| `message` | `VARCHAR` |
| `dedup_key` | `VARCHAR` |
| `escalation_level` | `INTEGER` |
| `acknowledged` | `BOOLEAN` |
| `acknowledged_by` | `VARCHAR` |
| `created_at` | `TIMESTAMP` |
| `acknowledged_at` | `TIMESTAMP` |
### `audit_events` (live rows: `0`)

| Column | DuckDB Type |
|---|---|
| `event_id` | `VARCHAR` |
| `actor` | `VARCHAR` |
| `role` | `VARCHAR` |
| `action` | `VARCHAR` |
| `resource` | `VARCHAR` |
| `correlation_id` | `VARCHAR` |
| `status` | `VARCHAR` |
| `details_json` | `VARCHAR` |
| `created_at` | `TIMESTAMP` |
### `backup_history` (live rows: `0`)

| Column | DuckDB Type |
|---|---|
| `backup_id` | `VARCHAR` |
| `backup_path` | `VARCHAR` |
| `sha256_manifest` | `VARCHAR` |
| `duckdb_size_bytes` | `BIGINT` |
| `records_count` | `BIGINT` |
| `verified_restore` | `BOOLEAN` |
| `created_at` | `TIMESTAMP` |
| `notes` | `VARCHAR` |
### `dataset_meta` (live rows: `3`)

| Column | DuckDB Type |
|---|---|
| `key` | `VARCHAR` |
| `value` | `VARCHAR` |
### `evaluation_ledger` (live rows: `0`)

| Column | DuckDB Type |
|---|---|
| `eval_id` | `VARCHAR` |
| `model_id` | `VARCHAR` |
| `model_family` | `VARCHAR` |
| `dataset_hash` | `VARCHAR` |
| `channel_id` | `VARCHAR` |
| `split_start_period` | `VARCHAR` |
| `split_end_period` | `VARCHAR` |
| `train_n` | `INTEGER` |
| `eval_n` | `INTEGER` |
| `accuracy` | `DOUBLE` |
| `precision_val` | `DOUBLE` |
| `recall_val` | `DOUBLE` |
| `f1_val` | `DOUBLE` |
| `brier_score` | `DOUBLE` |
| `log_loss_val` | `DOUBLE` |
| `ece` | `DOUBLE` |
| `ci_low` | `DOUBLE` |
| `ci_high` | `DOUBLE` |
| `n_eff` | `DOUBLE` |
| `passed_gate` | `BOOLEAN` |
| `gate_reason` | `VARCHAR` |
| `device_executed` | `VARCHAR` |
| `calibration_method` | `VARCHAR` |
| `created_at` | `TIMESTAMP` |
### `experiments` (live rows: `0`)

| Column | DuckDB Type |
|---|---|
| `experiment_id` | `VARCHAR` |
| `study_name` | `VARCHAR` |
| `model_family` | `VARCHAR` |
| `search_method` | `VARCHAR` |
| `dataset_hash` | `VARCHAR` |
| `trial_number` | `INTEGER` |
| `hyperparameters_json` | `VARCHAR` |
| `objective_name` | `VARCHAR` |
| `objective_value` | `DOUBLE` |
| `metrics_json` | `VARCHAR` |
| `device_executed` | `VARCHAR` |
| `duration_ms` | `DOUBLE` |
| `status` | `VARCHAR` |
| `created_at` | `TIMESTAMP` |
### `import_batches` (live rows: `9,941`)

| Column | DuckDB Type |
|---|---|
| `import_id` | `VARCHAR` |
| `filename` | `VARCHAR` |
| `imported_at` | `TIMESTAMP` |
| `rows_total` | `INTEGER` |
| `rows_valid` | `INTEGER` |
| `rows_excluded` | `INTEGER` |
| `source_type` | `VARCHAR` |
| `channel_id` | `VARCHAR` |
| `payload_sha256` | `VARCHAR` |
### `model_registry` (live rows: `0`)

| Column | DuckDB Type |
|---|---|
| `model_id` | `VARCHAR` |
| `family` | `VARCHAR` |
| `architecture` | `VARCHAR` |
| `version` | `VARCHAR` |
| `code_hash` | `VARCHAR` |
| `dataset_hash` | `VARCHAR` |
| `hyperparameters_json` | `VARCHAR` |
| `training_window_start` | `VARCHAR` |
| `training_window_end` | `VARCHAR` |
| `device_executed` | `VARCHAR` |
| `checkpoint_path` | `VARCHAR` |
| `is_champion` | `BOOLEAN` |
| `stage` | `VARCHAR` |
| `metrics_json` | `VARCHAR` |
| `calibration_method` | `VARCHAR` |
| `created_at` | `TIMESTAMP` |
### `parameter_history` (live rows: `0`)

| Column | DuckDB Type |
|---|---|
| `change_id` | `VARCHAR` |
| `param_group` | `VARCHAR` |
| `param_key` | `VARCHAR` |
| `old_value_json` | `VARCHAR` |
| `new_value_json` | `VARCHAR` |
| `actor` | `VARCHAR` |
| `reason` | `VARCHAR` |
| `requires_retrain` | `BOOLEAN` |
| `changed_at` | `TIMESTAMP` |
### `raw_imports` (live rows: `113,944`)

| Column | DuckDB Type |
|---|---|
| `import_id` | `VARCHAR` |
| `imported_at` | `TIMESTAMP` |
| `filename` | `VARCHAR` |
| `row_index` | `INTEGER` |
| `period` | `VARCHAR` |
| `number` | `VARCHAR` |
| `big_small` | `VARCHAR` |
| `colors` | `VARCHAR` |
| `raw_json` | `VARCHAR` |
| `channel_id` | `VARCHAR` |
### `record_revisions` (live rows: `1`)

| Column | DuckDB Type |
|---|---|
| `revision_id` | `VARCHAR` |
| `channel_id` | `VARCHAR` |
| `period` | `VARCHAR` |
| `existing_number` | `INTEGER` |
| `incoming_number` | `INTEGER` |
| `existing_big_small` | `VARCHAR` |
| `incoming_big_small` | `VARCHAR` |
| `existing_colors` | `VARCHAR` |
| `incoming_colors` | `VARCHAR` |
| `existing_import_id` | `VARCHAR` |
| `incoming_import_id` | `VARCHAR` |
| `conflict_type` | `VARCHAR` |
| `detected_at` | `TIMESTAMP` |
| `existing_event_time_utc` | `TIMESTAMP` |
| `incoming_event_time_utc` | `TIMESTAMP` |
### `records` (live rows: `4,664`)

| Column | DuckDB Type |
|---|---|
| `channel_id` | `VARCHAR` |
| `period` | `VARCHAR` |
| `event_time_utc` | `TIMESTAMP` |
| `number` | `INTEGER` |
| `big_small` | `VARCHAR` |
| `colors` | `VARCHAR` |
| `import_id` | `VARCHAR` |
| `imported_at` | `TIMESTAMP` |
### `round_telemetry` (live rows: `1,339`)

| Column | DuckDB Type |
|---|---|
| `period` | `VARCHAR` |
| `type_id` | `INTEGER` |
| `premium` | `VARCHAR` |
| `service_time` | `VARCHAR` |
| `raw_json` | `VARCHAR` |
| `captured_at` | `TIMESTAMP` |
| `provider_event_time_utc` | `TIMESTAMP` |
| `receipt_time_utc` | `TIMESTAMP` |
| `source_id` | `VARCHAR` |
### `source_registry` (live rows: `0`)

| Column | DuckDB Type |
|---|---|
| `source_id` | `VARCHAR` |
| `label` | `VARCHAR` |
| `source_type` | `VARCHAR` |
| `priority` | `INTEGER` |
| `channel_id` | `VARCHAR` |
| `endpoint_url` | `VARCHAR` |
| `enabled` | `BOOLEAN` |
| `state` | `VARCHAR` |
| `last_latency_ms` | `DOUBLE` |
| `reliability_score` | `DOUBLE` |
| `updated_at` | `TIMESTAMP` |
### `users_rbac` (live rows: `0`)

| Column | DuckDB Type |
|---|---|
| `username` | `VARCHAR` |
| `role` | `VARCHAR` |
| `password_hash` | `VARCHAR` |
| `api_token_hash` | `VARCHAR` |
| `enabled` | `BOOLEAN` |
| `created_at` | `TIMESTAMP` |
| `updated_at` | `TIMESTAMP` |

## Integrity & Concurrency Invariants
- Thread/process-safe connection handling in `database/connection.py` avoids concurrent DuckDB write lock conflicts across Streamlit, FastAPI, and CLI workers.
- Parameter mutations increment `tx_seq` in `dataset_meta` and append immutable entries to `parameter_history` and `audit_events`.
- `records` stores normalized draws (`0-4` Small vs `5-9` Big) scoped by channel (`save_records(conn, import_id, clean_df, channel_id=...)`).
