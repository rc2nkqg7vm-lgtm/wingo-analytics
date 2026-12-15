use serde_json::json;
use tempfile::TempDir;
use wingo_core::types::{CanonicalRecord, DrawColor, DrawSize};
use wingo_store::auth::{hash_password, verify_password, RBACManager};
use wingo_store::backup_dr::BackupDRManager;
use wingo_store::connection::scoped_connection;
use wingo_store::mlops::{
    acknowledge_alert, list_alerts, list_evaluations, list_experiments, ChampionChallengerManager,
};
use wingo_store::parameters::{parameter_specs, ParameterManager};
use wingo_store::repository::{load_records, upsert_canonical_records};
use wingo_store::schema::initialize_schema;

#[test]
fn schema_migration_15_tables_and_v1_upgrade() {
    let dir = TempDir::new().unwrap();
    let db_path = dir.path().join("legacy_v1.duckdb");

    // Seed a legacy v1 table missing channel_id, event_time_utc, big_small
    {
        let conn = duckdb::Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE records (period VARCHAR PRIMARY KEY, number INTEGER, colour VARCHAR, import_id VARCHAR);
             INSERT INTO records VALUES ('20261215100050001', 7, 'Green', 'old_batch');
             CREATE TABLE predictions_log (id VARCHAR);",
        )
        .unwrap();
    }

    scoped_connection(&db_path, false, 5.0, |conn| {
        initialize_schema(conn)?;
        let count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_schema = 'main'",
            [],
            |r| r.get(0),
        )?;
        assert!(count >= 16, "expected 15 core tables + archived predictions_log, got {count}");
        let big_small: String = conn.query_row(
            "SELECT big_small FROM records WHERE period = '20261215100050001'",
            [],
            |r| r.get(0),
        )?;
        assert_eq!(big_small, "Big");
        Ok(())
    })
    .unwrap();
}

#[test]
fn repository_upsert_conflicts_and_load() {
    let dir = TempDir::new().unwrap();
    let db_path = dir.path().join("repo.duckdb");
    let r1 = CanonicalRecord {
        channel_id: "wingo_30s".into(),
        period: "20261215100050001".into(),
        event_time_utc: None,
        number: 8,
        big_small: DrawSize::from_digit(8).as_str().into(),
        colors: DrawColor::from_digit(8).as_str().into(),
        import_id: Some("imp1".into()),
    };
    let s1 = upsert_canonical_records(&db_path, std::slice::from_ref(&r1), "yaarwin_api", None).unwrap();
    assert_eq!(s1.inserted, 1);

    let mut r2 = r1.clone();
    r2.number = 2;
    r2.big_small = "Small".into();
    let s2 = upsert_canonical_records(&db_path, &[r1, r2], "yaarwin_api", None).unwrap();
    assert_eq!(s2.exact_duplicates, 1);
    assert_eq!(s2.conflicting_duplicates, 1);

    let loaded = load_records(&db_path, Some("wingo_30s"), None).unwrap();
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].number, 8);
}

#[test]
fn rbac_parameters_dr_backup_and_mlops_gate() {
    let dir = TempDir::new().unwrap();
    let db_path = dir.path().join("ops.duckdb");

    // Password PBKDF2 Python vector / round-trip check
    let pw_hash = hash_password("wingo-secret", Some("0123456789abcdef0123456789abcdef"));
    assert!(pw_hash.starts_with("pbkdf2_sha256$"));
    assert!(verify_password("wingo-secret", &pw_hash));
    assert!(!verify_password("wrong", &pw_hash));

    let rbac = RBACManager::new(db_path.clone());
    let (user, tok) = rbac.create_or_update_user("owner", "Admin", Some("pass123"), None).unwrap();
    assert_eq!(user.role, "Admin");
    assert_eq!(rbac.authenticate_token(&tok).unwrap().unwrap().username, "owner");
    assert!(RBACManager::has_permission("Admin", "Operator"));
    assert!(!RBACManager::has_permission("Viewer", "Operator"));

    // Parameters: 22 specs + SSRF validation
    assert_eq!(parameter_specs().len(), 22);
    let pm = ParameterManager::new(db_path.clone());
    assert_eq!(pm.get("ingestion", "poll_interval_s").unwrap(), json!(30.0));
    pm.set_parameter("ingestion", "poll_interval_s", json!(15.0), "owner", "tune")
        .unwrap();
    assert_eq!(pm.get("ingestion", "poll_interval_s").unwrap(), json!(15.0));
    assert!(pm
        .set_parameter("operations", "target_website", json!("ftp://bad"), "owner", "ssrf")
        .is_err());

    // Backup + corrupt salvage + restore
    let rec = CanonicalRecord {
        channel_id: "wingo_30s".into(),
        period: "20261215100050009".into(),
        event_time_utc: None,
        number: 5,
        big_small: "Big".into(),
        colors: "Green|Violet".into(),
        import_id: Some("imp_dr".into()),
    };
    upsert_canonical_records(&db_path, &[rec], "yaarwin_api", None).unwrap();
    let dr = BackupDRManager::new(db_path.clone(), Some(dir.path().join("backups")));
    let bkp = dr.create_backup(Some("pre-corrupt"), 7).unwrap();
    let check = dr.verify_restore_integrity(&bkp.backup_id).unwrap();
    assert!(check.verified);
    assert_eq!(check.restored_records_count, 1);

    // Corrupt live DB and verify restore requires confirm=true and succeeds
    std::fs::write(&db_path, b"CORRUPTED_BYTES").unwrap();
    assert!(dr.restore_backup(&bkp.backup_id, false).is_err());
    let restored_count = dr.restore_backup(&bkp.backup_id, true).unwrap();
    assert_eq!(restored_count, 1);
    assert_eq!(load_records(&db_path, None, None).unwrap().len(), 1);

    // Champion-Challenger gate
    let verdict = ChampionChallengerManager::evaluate_challenger(Some(0.24), Some(0.05), 0.23, 0.04, 40, true);
    assert!(verdict.promote);

    // Seed evaluation_ledger, experiments, and alert_history and verify DuckDB MLOps queries
    scoped_connection(&db_path, false, 5.0, |conn| {
        initialize_schema(conn)?;
        conn.execute(
            "INSERT INTO evaluation_ledger (eval_id, model_family, accuracy, brier_score, passed_gate)
             VALUES ('ev1', 'markov', 0.56, 0.23, TRUE)",
            [],
        )?;
        conn.execute(
            "INSERT INTO experiments (experiment_id, study_name, model_family, search_method, trial_number, objective_name, objective_value)
             VALUES ('exp1', 'std_study', 'markov', 'grid', 1, 'brier', 0.23)",
            [],
        )?;
        conn.execute(
            "INSERT INTO alert_history (alert_id, severity, category, title, message, dedup_key)
             VALUES ('alt1', 'warning', 'drift', 'Drift spike', 'KS p < 0.01', 'drift:ks')",
            [],
        )?;
        Ok(())
    })
    .unwrap();

    assert_eq!(list_evaluations(&db_path, Some("markov"), None, 10).unwrap().len(), 1);
    assert_eq!(list_evaluations(&db_path, Some("hmm"), None, 10).unwrap().len(), 0);
    assert_eq!(list_experiments(&db_path, Some("std_study"), 10).unwrap().len(), 1);
    assert_eq!(list_alerts(&db_path, true, 10).unwrap().len(), 1);
    assert!(acknowledge_alert(&db_path, "alt1", "owner").unwrap());
    assert_eq!(list_alerts(&db_path, true, 10).unwrap().len(), 0);
    assert_eq!(list_alerts(&db_path, false, 10).unwrap().len(), 1);
}
