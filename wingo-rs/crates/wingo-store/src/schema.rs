use crate::connection::StoreError;
use duckdb::Connection;
use std::collections::HashSet;

pub const SCHEMA_VERSION: &str = "2.0.0";
pub const MLOPS_SCHEMA_VERSION: &str = "3.0.0";

const DDL_CORE_AND_MLOPS: &str = r#"
CREATE TABLE IF NOT EXISTS raw_imports (
    import_id   VARCHAR NOT NULL,
    channel_id  VARCHAR NOT NULL DEFAULT 'default',
    imported_at TIMESTAMP DEFAULT current_timestamp,
    filename    VARCHAR,
    row_index   INTEGER,
    period      VARCHAR,
    number      VARCHAR,
    big_small   VARCHAR,
    colors      VARCHAR,
    raw_json    VARCHAR
);
CREATE TABLE IF NOT EXISTS records (
    channel_id      VARCHAR NOT NULL DEFAULT 'default',
    period          VARCHAR NOT NULL,
    event_time_utc  TIMESTAMP,
    number          INTEGER NOT NULL CHECK (number BETWEEN 0 AND 9),
    big_small       VARCHAR,
    colors          VARCHAR,
    import_id       VARCHAR NOT NULL,
    imported_at     TIMESTAMP DEFAULT current_timestamp,
    PRIMARY KEY (channel_id, period)
);
CREATE TABLE IF NOT EXISTS import_batches (
    import_id       VARCHAR PRIMARY KEY,
    channel_id      VARCHAR NOT NULL DEFAULT 'default',
    filename        VARCHAR,
    imported_at     TIMESTAMP DEFAULT current_timestamp,
    rows_total      INTEGER,
    rows_valid      INTEGER,
    rows_excluded   INTEGER,
    source_type     VARCHAR,
    payload_sha256  VARCHAR
);
CREATE TABLE IF NOT EXISTS record_revisions (
    revision_id             VARCHAR PRIMARY KEY,
    channel_id              VARCHAR NOT NULL,
    period                  VARCHAR NOT NULL,
    existing_number         INTEGER,
    incoming_number         INTEGER,
    existing_big_small      VARCHAR,
    incoming_big_small      VARCHAR,
    existing_colors         VARCHAR,
    incoming_colors         VARCHAR,
    existing_event_time_utc TIMESTAMP,
    incoming_event_time_utc TIMESTAMP,
    existing_import_id      VARCHAR,
    incoming_import_id      VARCHAR,
    conflict_type           VARCHAR NOT NULL,
    detected_at             TIMESTAMP DEFAULT current_timestamp
);
CREATE TABLE IF NOT EXISTS dataset_meta (
    key    VARCHAR PRIMARY KEY,
    value  VARCHAR
);
CREATE TABLE IF NOT EXISTS round_telemetry (
    period                   VARCHAR PRIMARY KEY,
    type_id                  INTEGER DEFAULT 30,
    premium                  VARCHAR,
    service_time             VARCHAR,
    raw_json                 VARCHAR,
    captured_at              TIMESTAMP DEFAULT current_timestamp,
    provider_event_time_utc  TIMESTAMP,
    receipt_time_utc         TIMESTAMP,
    source_id                VARCHAR DEFAULT 'yaarwin_primary'
);
CREATE TABLE IF NOT EXISTS model_registry (
    model_id              VARCHAR PRIMARY KEY,
    family                VARCHAR NOT NULL,
    architecture          VARCHAR NOT NULL,
    version               VARCHAR NOT NULL,
    code_hash             VARCHAR,
    dataset_hash          VARCHAR,
    hyperparameters_json  VARCHAR,
    training_window_start VARCHAR,
    training_window_end   VARCHAR,
    device_executed       VARCHAR NOT NULL DEFAULT 'cpu',
    checkpoint_path       VARCHAR,
    is_champion           BOOLEAN DEFAULT FALSE,
    stage                 VARCHAR NOT NULL DEFAULT 'experimental',
    metrics_json          VARCHAR,
    calibration_method    VARCHAR,
    created_at            TIMESTAMP DEFAULT current_timestamp
);
CREATE TABLE IF NOT EXISTS experiments (
    experiment_id        VARCHAR PRIMARY KEY,
    study_name           VARCHAR NOT NULL,
    model_family         VARCHAR NOT NULL,
    search_method        VARCHAR NOT NULL,
    dataset_hash         VARCHAR,
    trial_number         INTEGER NOT NULL,
    hyperparameters_json VARCHAR,
    objective_name       VARCHAR NOT NULL,
    objective_value      DOUBLE,
    metrics_json         VARCHAR,
    device_executed      VARCHAR NOT NULL DEFAULT 'cpu',
    duration_ms          DOUBLE,
    status               VARCHAR NOT NULL DEFAULT 'completed',
    created_at           TIMESTAMP DEFAULT current_timestamp
);
CREATE TABLE IF NOT EXISTS evaluation_ledger (
    eval_id             VARCHAR PRIMARY KEY,
    model_id            VARCHAR,
    model_family        VARCHAR NOT NULL,
    dataset_hash        VARCHAR,
    channel_id          VARCHAR NOT NULL DEFAULT 'default',
    split_start_period  VARCHAR,
    split_end_period    VARCHAR,
    train_n             INTEGER,
    eval_n              INTEGER,
    accuracy            DOUBLE,
    precision_val       DOUBLE,
    recall_val          DOUBLE,
    f1_val              DOUBLE,
    brier_score         DOUBLE,
    log_loss_val        DOUBLE,
    ece                 DOUBLE,
    ci_low              DOUBLE,
    ci_high             DOUBLE,
    n_eff               DOUBLE,
    passed_gate         BOOLEAN,
    gate_reason         VARCHAR,
    device_executed     VARCHAR NOT NULL DEFAULT 'cpu',
    calibration_method  VARCHAR,
    created_at          TIMESTAMP DEFAULT current_timestamp
);
CREATE TABLE IF NOT EXISTS parameter_history (
    change_id        VARCHAR PRIMARY KEY,
    param_group      VARCHAR NOT NULL,
    param_key        VARCHAR NOT NULL,
    old_value_json   VARCHAR,
    new_value_json   VARCHAR NOT NULL,
    actor            VARCHAR NOT NULL DEFAULT 'system',
    reason           VARCHAR,
    requires_retrain BOOLEAN DEFAULT FALSE,
    changed_at       TIMESTAMP DEFAULT current_timestamp
);
CREATE TABLE IF NOT EXISTS source_registry (
    source_id         VARCHAR PRIMARY KEY,
    label             VARCHAR NOT NULL,
    source_type       VARCHAR NOT NULL,
    priority          INTEGER NOT NULL,
    channel_id        VARCHAR NOT NULL,
    endpoint_url      VARCHAR,
    enabled           BOOLEAN DEFAULT TRUE,
    state             VARCHAR DEFAULT 'STANDBY',
    last_latency_ms   DOUBLE DEFAULT 0.0,
    reliability_score DOUBLE DEFAULT 1.0,
    updated_at        TIMESTAMP DEFAULT current_timestamp
);
CREATE TABLE IF NOT EXISTS alert_history (
    alert_id         VARCHAR PRIMARY KEY,
    severity         VARCHAR NOT NULL,
    category         VARCHAR NOT NULL,
    title            VARCHAR NOT NULL,
    message          VARCHAR NOT NULL,
    dedup_key        VARCHAR NOT NULL,
    escalation_level INTEGER DEFAULT 1,
    acknowledged     BOOLEAN DEFAULT FALSE,
    acknowledged_by  VARCHAR,
    created_at       TIMESTAMP DEFAULT current_timestamp,
    acknowledged_at  TIMESTAMP
);
CREATE TABLE IF NOT EXISTS backup_history (
    backup_id          VARCHAR PRIMARY KEY,
    backup_path        VARCHAR NOT NULL,
    sha256_manifest    VARCHAR NOT NULL,
    duckdb_size_bytes  BIGINT,
    records_count      BIGINT,
    verified_restore   BOOLEAN DEFAULT FALSE,
    created_at         TIMESTAMP DEFAULT current_timestamp,
    notes              VARCHAR
);
CREATE TABLE IF NOT EXISTS audit_events (
    event_id        VARCHAR PRIMARY KEY,
    actor           VARCHAR NOT NULL,
    role            VARCHAR NOT NULL,
    action          VARCHAR NOT NULL,
    resource        VARCHAR,
    correlation_id  VARCHAR,
    status          VARCHAR NOT NULL,
    details_json    VARCHAR,
    created_at      TIMESTAMP DEFAULT current_timestamp
);
CREATE TABLE IF NOT EXISTS users_rbac (
    username        VARCHAR PRIMARY KEY,
    role            VARCHAR NOT NULL CHECK (role IN ('Admin', 'Operator', 'Viewer')),
    password_hash   VARCHAR NOT NULL,
    api_token_hash  VARCHAR,
    enabled         BOOLEAN DEFAULT TRUE,
    created_at      TIMESTAMP DEFAULT current_timestamp,
    updated_at      TIMESTAMP DEFAULT current_timestamp
);
CREATE INDEX IF NOT EXISTS idx_records_event_time ON records (event_time_utc);
CREATE INDEX IF NOT EXISTS idx_records_import_id ON records (import_id);
CREATE INDEX IF NOT EXISTS idx_revisions_incoming ON record_revisions (incoming_import_id);
CREATE INDEX IF NOT EXISTS idx_revisions_existing ON record_revisions (existing_import_id);
CREATE INDEX IF NOT EXISTS idx_raw_imports_id ON raw_imports (import_id);
CREATE INDEX IF NOT EXISTS idx_evaluation_ledger_created ON evaluation_ledger (created_at);
CREATE INDEX IF NOT EXISTS idx_audit_events_created ON audit_events (created_at);
CREATE INDEX IF NOT EXISTS idx_users_rbac_token_hash ON users_rbac (api_token_hash);
CREATE INDEX IF NOT EXISTS idx_alert_history_dedup ON alert_history (dedup_key);
"#;

pub fn table_exists(conn: &Connection, table_name: &str) -> Result<bool, StoreError> {
    let cnt: i64 = conn.query_row(
        "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?",
        [table_name],
        |r| r.get(0),
    )?;
    Ok(cnt > 0)
}

fn table_columns(conn: &Connection, table_name: &str) -> Result<HashSet<String>, StoreError> {
    if !table_exists(conn, table_name)? {
        return Ok(HashSet::new());
    }
    let mut stmt = conn.prepare(&format!("PRAGMA table_info('{table_name}')"))?;
    let rows = stmt.query_map([], |r| r.get::<_, String>(1))?;
    let mut cols = HashSet::new();
    for name in rows {
        cols.insert(name?.to_ascii_lowercase());
    }
    Ok(cols)
}

fn migrate_legacy_tables(conn: &Connection) -> Result<(), StoreError> {
    if table_exists(conn, "import_batches")? {
        let cols = table_columns(conn, "import_batches")?;
        if !cols.contains("channel_id") {
            conn.execute_batch(
                "ALTER TABLE import_batches ADD COLUMN channel_id VARCHAR DEFAULT 'default';",
            )?;
        }
        if !cols.contains("payload_sha256") {
            conn.execute_batch("ALTER TABLE import_batches ADD COLUMN payload_sha256 VARCHAR;")?;
        }
    }

    if table_exists(conn, "raw_imports")? {
        let cols = table_columns(conn, "raw_imports")?;
        if !cols.contains("channel_id") {
            conn.execute_batch(
                "ALTER TABLE raw_imports ADD COLUMN channel_id VARCHAR DEFAULT 'default';",
            )?;
        }
    }

    if table_exists(conn, "records")? {
        let cols = table_columns(conn, "records")?;
        if !cols.contains("channel_id") || !cols.contains("event_time_utc") {
            let has_batches = table_exists(conn, "import_batches")?;
            let has_telemetry = table_exists(conn, "round_telemetry")?;
            conn.execute_batch(
                "DROP TABLE IF EXISTS _records_v2_migrating;
                 CREATE TABLE _records_v2_migrating (
                     channel_id      VARCHAR NOT NULL DEFAULT 'default',
                     period          VARCHAR NOT NULL,
                     event_time_utc  TIMESTAMP,
                     number          INTEGER NOT NULL CHECK (number BETWEEN 0 AND 9),
                     big_small       VARCHAR,
                     colors          VARCHAR,
                     import_id       VARCHAR NOT NULL,
                     imported_at     TIMESTAMP DEFAULT current_timestamp,
                     PRIMARY KEY (channel_id, period)
                 );",
            )?;

            let batch_join = if has_batches {
                "LEFT JOIN import_batches b ON r.import_id = b.import_id"
            } else {
                ""
            };
            let source_expr = if has_batches {
                "COALESCE(b.source_type, '')"
            } else {
                "''"
            };
            let tel_join = if has_telemetry {
                "LEFT JOIN round_telemetry rt ON r.period = rt.period"
            } else {
                ""
            };
            let evt_expr = if has_telemetry {
                "TRY_CAST(rt.service_time AS TIMESTAMP) - INTERVAL '5 hours 30 minutes'"
            } else {
                "CAST(NULL AS TIMESTAMP)"
            };
            let bs_expr = if cols.contains("big_small") {
                "r.big_small"
            } else {
                "CASE WHEN r.number >= 5 THEN 'Big' ELSE 'Small' END"
            };
            let col_expr = if cols.contains("colors") {
                "r.colors"
            } else if cols.contains("colour") {
                "r.colour"
            } else {
                "CAST(NULL AS VARCHAR)"
            };
            let imp_id_expr = if cols.contains("import_id") {
                "r.import_id"
            } else {
                "'legacy_migration'"
            };
            let imp_at_expr = if cols.contains("imported_at") {
                "r.imported_at"
            } else {
                "current_timestamp"
            };

            let sql = format!(
                "INSERT OR IGNORE INTO _records_v2_migrating
                    (channel_id, period, event_time_utc, number, big_small, colors, import_id, imported_at)
                 SELECT
                    CASE
                        WHEN r.period LIKE 'SYNTH%' THEN 'synthetic_rng'
                        WHEN r.period LIKE 'SIM-%' THEN 'simulation_fallback'
                        WHEN {source_expr} = 'synthetic' THEN 'synthetic_rng'
                        WHEN {source_expr} LIKE 'simulation%' THEN 'simulation_fallback'
                        WHEN {source_expr} LIKE 'yaarwin%' THEN 'wingo_30s'
                        WHEN {source_expr} IN ('csv', 'excel', 'parquet') THEN 'uploaded_csv'
                        ELSE 'default'
                    END AS channel_id,
                    r.period,
                    {evt_expr} AS event_time_utc,
                    r.number,
                    {bs_expr} AS big_small,
                    {col_expr} AS colors,
                    {imp_id_expr} AS import_id,
                    {imp_at_expr} AS imported_at
                 FROM records r
                 {batch_join}
                 {tel_join};
                 DROP TABLE records;
                 ALTER TABLE _records_v2_migrating RENAME TO records;"
            );
            conn.execute_batch("BEGIN TRANSACTION;")?;
            if let Err(err) = conn.execute_batch(&sql) {
                let _ = conn.execute_batch("ROLLBACK;");
                return Err(err.into());
            }
            conn.execute_batch("COMMIT;")?;
        }
    }

    if table_exists(conn, "record_revisions")? {
        let cols = table_columns(conn, "record_revisions")?;
        if !cols.contains("existing_event_time_utc") {
            conn.execute_batch(
                "ALTER TABLE record_revisions ADD COLUMN existing_event_time_utc TIMESTAMP;",
            )?;
        }
        if !cols.contains("incoming_event_time_utc") {
            conn.execute_batch(
                "ALTER TABLE record_revisions ADD COLUMN incoming_event_time_utc TIMESTAMP;",
            )?;
        }
    }

    if table_exists(conn, "round_telemetry")? {
        let cols = table_columns(conn, "round_telemetry")?;
        if !cols.contains("provider_event_time_utc") {
            conn.execute_batch(
                "ALTER TABLE round_telemetry ADD COLUMN provider_event_time_utc TIMESTAMP;",
            )?;
        }
        if !cols.contains("receipt_time_utc") {
            conn.execute_batch(
                "ALTER TABLE round_telemetry ADD COLUMN receipt_time_utc TIMESTAMP;",
            )?;
        }
        if !cols.contains("source_id") {
            conn.execute_batch(
                "ALTER TABLE round_telemetry ADD COLUMN source_id VARCHAR DEFAULT 'yaarwin_primary';",
            )?;
        }
    }

    if table_exists(conn, "predictions_log")?
        && !table_exists(conn, "_archived_legacy_predictions_log")?
    {
        conn.execute_batch(
            "ALTER TABLE predictions_log RENAME TO _archived_legacy_predictions_log;",
        )?;
    }

    Ok(())
}

pub fn initialize_schema(conn: &Connection) -> Result<(), StoreError> {
    migrate_legacy_tables(conn)?;
    conn.execute_batch(DDL_CORE_AND_MLOPS)?;
    conn.execute_batch("INSERT OR IGNORE INTO dataset_meta (key, value) VALUES ('tx_seq', '1');")?;
    conn.execute(
        "INSERT OR REPLACE INTO dataset_meta (key, value) VALUES ('schema_version', ?)",
        [SCHEMA_VERSION],
    )?;
    conn.execute(
        "INSERT OR REPLACE INTO dataset_meta (key, value) VALUES ('mlops_schema_version', ?)",
        [MLOPS_SCHEMA_VERSION],
    )?;
    Ok(())
}
