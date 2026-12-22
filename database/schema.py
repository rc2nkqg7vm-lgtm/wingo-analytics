"""DuckDB schema definitions and idempotent migrations for WinGo Analytics.

Unified V1 + V2 + MLOps schema (core ``SCHEMA_VERSION = "2.0.0"``,
additive ``MLOPS_SCHEMA_VERSION = "3.0.0"``):
- Preserves all core V2 tables (``records``, ``import_batches``, ``raw_imports``,
  ``record_revisions``, ``dataset_meta``) and restored V1 ``round_telemetry``.
- Adds idempotent MLOps & operations tables:
  ``model_registry``, ``experiments``, ``evaluation_ledger``, ``parameter_history``,
  ``source_registry``, ``alert_history``, ``backup_history``, ``audit_events``,
  and ``users_rbac``.
"""

from __future__ import annotations

import duckdb

SCHEMA_VERSION = "2.0.0"
MLOPS_SCHEMA_VERSION = "3.0.0"

_RAW_IMPORTS_DDL = """\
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
"""

_RECORDS_DDL = """\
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
"""

_IMPORT_BATCHES_DDL = """\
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
"""

_RECORD_REVISIONS_DDL = """\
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
"""

_DATASET_META_DDL = """\
CREATE TABLE IF NOT EXISTS dataset_meta (
    key    VARCHAR PRIMARY KEY,
    value  VARCHAR
);
"""

_ROUND_TELEMETRY_DDL = """\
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
"""

_MODEL_REGISTRY_DDL = """\
CREATE TABLE IF NOT EXISTS model_registry (
    model_id             VARCHAR PRIMARY KEY,
    family               VARCHAR NOT NULL,
    architecture         VARCHAR NOT NULL,
    version              VARCHAR NOT NULL,
    code_hash            VARCHAR,
    dataset_hash         VARCHAR,
    hyperparameters_json VARCHAR,
    training_window_start VARCHAR,
    training_window_end   VARCHAR,
    device_executed      VARCHAR NOT NULL DEFAULT 'cpu',
    checkpoint_path      VARCHAR,
    is_champion          BOOLEAN DEFAULT FALSE,
    stage                VARCHAR NOT NULL DEFAULT 'experimental',
    metrics_json         VARCHAR,
    calibration_method   VARCHAR,
    created_at           TIMESTAMP DEFAULT current_timestamp
);
"""

_EXPERIMENTS_DDL = """\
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
"""

_EVALUATION_LEDGER_DDL = """\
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
"""

_PARAMETER_HISTORY_DDL = """\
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
"""

_SOURCE_REGISTRY_DDL = """\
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
"""

_ALERT_HISTORY_DDL = """\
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
"""

_BACKUP_HISTORY_DDL = """\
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
"""

_AUDIT_EVENTS_DDL = """\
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
"""

_USERS_RBAC_DDL = """\
CREATE TABLE IF NOT EXISTS users_rbac (
    username        VARCHAR PRIMARY KEY,
    role            VARCHAR NOT NULL CHECK (role IN ('Admin', 'Operator', 'Viewer')),
    password_hash   VARCHAR NOT NULL,
    api_token_hash  VARCHAR,
    enabled         BOOLEAN DEFAULT TRUE,
    created_at      TIMESTAMP DEFAULT current_timestamp,
    updated_at      TIMESTAMP DEFAULT current_timestamp
);
"""


def _table_exists(conn: duckdb.DuckDBPyConnection, table_name: str) -> bool:
    rows = conn.execute(
        "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?",
        [table_name],
    ).fetchall()
    row = rows[0] if rows else None
    return bool(row and row[0] > 0)


def _table_columns(conn: duckdb.DuckDBPyConnection, table_name: str) -> set[str]:
    if not _table_exists(conn, table_name):
        return set()
    rows = conn.execute(f"PRAGMA table_info('{table_name}')").fetchall()
    return {str(r[1]).lower() for r in rows}


def _migrate_legacy_tables(conn: duckdb.DuckDBPyConnection) -> None:
    """Safely upgrade pre-remediation v1 DuckDB databases without losing records."""
    if _table_exists(conn, "import_batches"):
        batch_cols = _table_columns(conn, "import_batches")
        if "channel_id" not in batch_cols:
            conn.execute("ALTER TABLE import_batches ADD COLUMN channel_id VARCHAR DEFAULT 'default'")
        if "payload_sha256" not in batch_cols:
            conn.execute("ALTER TABLE import_batches ADD COLUMN payload_sha256 VARCHAR")

    if _table_exists(conn, "raw_imports"):
        raw_cols = _table_columns(conn, "raw_imports")
        if "channel_id" not in raw_cols:
            conn.execute("ALTER TABLE raw_imports ADD COLUMN channel_id VARCHAR DEFAULT 'default'")

    if _table_exists(conn, "records"):
        rec_cols = _table_columns(conn, "records")
        if "channel_id" not in rec_cols or "event_time_utc" not in rec_cols:
            has_batches = _table_exists(conn, "import_batches")
            has_telemetry = _table_exists(conn, "round_telemetry")
            conn.execute("DROP TABLE IF EXISTS _records_v2_migrating")
            conn.execute(
                """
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
                )
                """
            )
            batch_join = "LEFT JOIN import_batches b ON r.import_id = b.import_id" if has_batches else ""
            source_expr = (
                "COALESCE(b.source_type, '')" if has_batches else "''"
            )
            tel_join = "LEFT JOIN round_telemetry rt ON r.period = rt.period" if has_telemetry else ""
            evt_expr = (
                "TRY_CAST(rt.service_time AS TIMESTAMP) - INTERVAL '5 hours 30 minutes'"
                if has_telemetry
                else "CAST(NULL AS TIMESTAMP)"
            )
            big_small_expr = (
                "r.big_small"
                if "big_small" in rec_cols
                else "CASE WHEN r.number >= 5 THEN 'Big' ELSE 'Small' END"
            )
            color_expr = (
                "r.colors"
                if "colors" in rec_cols
                else ("r.colour" if "colour" in rec_cols else "CAST(NULL AS VARCHAR)")
            )
            imp_id_expr = "r.import_id" if "import_id" in rec_cols else "'legacy_migration'"
            imp_at_expr = "r.imported_at" if "imported_at" in rec_cols else "current_timestamp"
            started_tx = False
            try:
                conn.execute("BEGIN TRANSACTION")
                started_tx = True
            except duckdb.Error:
                started_tx = False
            try:
                conn.execute(
                    f"""
                    INSERT OR IGNORE INTO _records_v2_migrating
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
                        {big_small_expr} AS big_small,
                        {color_expr} AS colors,
                        {imp_id_expr} AS import_id,
                        {imp_at_expr} AS imported_at
                    FROM records r
                    {batch_join}
                    {tel_join}
                    """
                )
                conn.execute("DROP TABLE records")
                conn.execute("ALTER TABLE _records_v2_migrating RENAME TO records")
                if started_tx:
                    conn.execute("COMMIT")
            except Exception:
                if started_tx:
                    try:
                        conn.execute("ROLLBACK")
                    except duckdb.Error:
                        pass
                raise

    if _table_exists(conn, "record_revisions"):
        rev_cols = _table_columns(conn, "record_revisions")
        if "existing_event_time_utc" not in rev_cols:
            conn.execute("ALTER TABLE record_revisions ADD COLUMN existing_event_time_utc TIMESTAMP")
        if "incoming_event_time_utc" not in rev_cols:
            conn.execute("ALTER TABLE record_revisions ADD COLUMN incoming_event_time_utc TIMESTAMP")

    if _table_exists(conn, "round_telemetry"):
        rt_cols = _table_columns(conn, "round_telemetry")
        if "provider_event_time_utc" not in rt_cols:
            conn.execute("ALTER TABLE round_telemetry ADD COLUMN provider_event_time_utc TIMESTAMP")
        if "receipt_time_utc" not in rt_cols:
            conn.execute("ALTER TABLE round_telemetry ADD COLUMN receipt_time_utc TIMESTAMP")
        if "source_id" not in rt_cols:
            conn.execute("ALTER TABLE round_telemetry ADD COLUMN source_id VARCHAR DEFAULT 'yaarwin_primary'")

    # Preserve legacy forward-prediction data non-destructively by archiving rather than dropping
    if _table_exists(conn, "predictions_log") and not _table_exists(conn, "_archived_legacy_predictions_log"):
        conn.execute("ALTER TABLE predictions_log RENAME TO _archived_legacy_predictions_log")


def initialize_schema(conn: duckdb.DuckDBPyConnection) -> None:
    """Create or migrate WinGo Analytics unified research & MLOps tables idempotently."""
    _migrate_legacy_tables(conn)
    conn.execute(_RAW_IMPORTS_DDL)
    conn.execute(_RECORDS_DDL)
    conn.execute(_IMPORT_BATCHES_DDL)
    conn.execute(_RECORD_REVISIONS_DDL)
    conn.execute(_DATASET_META_DDL)
    conn.execute(_ROUND_TELEMETRY_DDL)
    conn.execute(_MODEL_REGISTRY_DDL)
    conn.execute(_EXPERIMENTS_DDL)
    conn.execute(_EVALUATION_LEDGER_DDL)
    conn.execute(_PARAMETER_HISTORY_DDL)
    conn.execute(_SOURCE_REGISTRY_DDL)
    conn.execute(_ALERT_HISTORY_DDL)
    conn.execute(_BACKUP_HISTORY_DDL)
    conn.execute(_AUDIT_EVENTS_DDL)
    conn.execute(_USERS_RBAC_DDL)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_records_event_time ON records (event_time_utc)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_records_import_id ON records (import_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_revisions_incoming ON record_revisions (incoming_import_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_revisions_existing ON record_revisions (existing_import_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_raw_imports_id ON raw_imports (import_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_evaluation_ledger_created ON evaluation_ledger (created_at)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_audit_events_created ON audit_events (created_at)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_users_rbac_token_hash ON users_rbac (api_token_hash)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_alert_history_dedup ON alert_history (dedup_key)")
    conn.execute("INSERT OR IGNORE INTO dataset_meta (key, value) VALUES ('tx_seq', '1')")
    conn.execute(
        "INSERT OR REPLACE INTO dataset_meta (key, value) VALUES ('schema_version', ?)",
        [SCHEMA_VERSION],
    )
    conn.execute(
        "INSERT OR REPLACE INTO dataset_meta (key, value) VALUES ('mlops_schema_version', ?)",
        [MLOPS_SCHEMA_VERSION],
    )
