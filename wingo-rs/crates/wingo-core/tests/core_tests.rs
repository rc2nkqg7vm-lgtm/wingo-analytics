use wingo_core::exports::{escape_latex, export_normalized_csv};
use wingo_core::ingest::{
    MAX_UPLOAD_BYTES, clean_period_cell, ingest_csv_bytes, sanitize_spreadsheet_cell,
};
use wingo_core::security::{mask_secret_string, sanitize_log_message, validate_external_url};
use wingo_core::temporal::{
    advance_yaarwin_period, annotate_contiguity, parse_yaarwin_period, yaarwin_period_distance,
};
use wingo_core::types::{CanonicalRecord, DrawColor, DrawSize};

#[test]
fn yaarwin_period_midnight_and_leap_rollover() {
    let parsed = parse_yaarwin_period("20261111100052880").expect("valid 30s period");
    assert_eq!(parsed.series_code, "10005");
    assert_eq!(parsed.draw_index, 2880);
    assert_eq!(parsed.daily_max_draws, 2880);

    assert_eq!(
        advance_yaarwin_period("20261111100052880", 1).as_deref(),
        Some("20261112100050001")
    );
    assert_eq!(
        advance_yaarwin_period("20261112100050001", -1).as_deref(),
        Some("20261111100052880")
    );
    assert_eq!(
        advance_yaarwin_period("20240229100052880", 1).as_deref(),
        Some("20240301100050001")
    );
    assert_eq!(
        yaarwin_period_distance("20261111100052880", "20261112100050002"),
        Some(2)
    );
    assert_eq!(yaarwin_period_distance("20261111100050001", "20261111100010002"), None);
}

#[test]
fn contiguity_splits_on_gaps_and_channels() {
    let mk = |ch: &str, p: &str, n: u8| CanonicalRecord {
        channel_id: ch.into(),
        period: p.into(),
        event_time_utc: None,
        number: n,
        big_small: DrawSize::from_digit(n).as_str().into(),
        colors: DrawColor::from_digit(n).as_str().into(),
        import_id: None,
    };
    let recs = vec![
        mk("wingo_30s", "20261111100052880", 7),
        mk("wingo_30s", "20261112100050001", 2),
        mk("wingo_30s", "20261112100050003", 5),
        mk("wingo_1m", "20261112100010001", 0),
    ];
    let res = annotate_contiguity(&recs);
    assert_eq!(res.is_contiguous_prev, vec![false, true, false, false]);
    assert_eq!(res.segment_ids, vec![1, 1, 2, 3]);
    assert_eq!(res.missing_periods_count, 1);
    assert_eq!(res.sequence_gaps_count, 1);
}

#[test]
fn owasp_csv_sanitization_and_ingest_conflicts() {
    assert_eq!(sanitize_spreadsheet_cell("=CMD()"), "'=CMD()");
    assert_eq!(sanitize_spreadsheet_cell("\n=SUM(A1)"), "'\n=SUM(A1)");
    assert_eq!(sanitize_spreadsheet_cell(" +42"), "' +42");
    assert_eq!(sanitize_spreadsheet_cell("NormalText"), "NormalText");
    assert_eq!(clean_period_cell(" #20261201100050001.00 ").as_deref(), Some("20261201100050001"));

    let csv_data = b"issue_no,digit,size\n20261201100050001.0,7,Big\n20261201100050001,7,Big\n20261201100050001,2,Small\n";
    let res = ingest_csv_bytes(csv_data, "wingo_30s").expect("valid csv");
    assert_eq!(res.records.len(), 1);
    assert_eq!(res.exact_duplicates, 1);
    assert_eq!(res.conflict_duplicates, 1);
    assert_eq!(res.records[0].period, "20261201100050001");
    assert_eq!(res.records[0].colors, "Green");

    let mut evil = res.records.clone();
    evil[0].period = "=HYPERLINK(\"x\")".into();
    let csv_bytes = String::from_utf8(export_normalized_csv(&evil)).unwrap();
    assert!(csv_bytes.contains("'=HYPERLINK"));

    let huge = vec![b'a'; MAX_UPLOAD_BYTES + 1];
    assert!(ingest_csv_bytes(&huge, "wingo_30s").is_err());
}

#[test]
fn ssrf_secret_masking_and_latex_escape() {
    assert!(!validate_external_url("http://169.254.169.254/latest", false));
    assert!(!validate_external_url("https://[::ffff:127.0.0.1]/admin", false));
    assert!(!validate_external_url("https://100.64.0.1/hook", false));
    assert!(!validate_external_url("https://localhost./api", false));
    assert!(!validate_external_url("http://example.com/api", false));
    assert!(!validate_external_url("https://[::1]evil.com/admin", true));
    assert!(!validate_external_url("https://0177.0.0.1/admin", true));
    assert!(!validate_external_url("https://127.1/admin", true));
    assert!(!validate_external_url("https://metadata/computeMetadata/v1/", true));
    assert!(validate_external_url("https://api.yaarwapi62in.com/api/webapi", false));
    assert!(validate_external_url("http://127.0.0.1:8000/hook", true));

    assert_eq!(mask_secret_string("short", 3, 3), "********");
    let redacted = sanitize_log_message(
        "Authorization: Bearer abcdef1234567890 url=https://api.telegram.org/bot123456789:ABCDEFabcdef1234567890ABCDEFabcdef/sendMessage password=\"mysecret\"",
    );
    assert!(!redacted.contains("abcdef1234567890"));
    assert!(!redacted.contains("123456789:ABCDEFabcdef1234567890ABCDEFabcdef"));
    assert!(!redacted.contains("mysecret"));

    assert_eq!(escape_latex("50% & _score #1 $x"), r"50\% \& \_score \#1 \$x");

    // Non-ASCII Unicode digits must not panic on UTF-8 byte slicing
    assert!(wingo_core::temporal::parse_yaarwin_period("202\u{0666}1111100050001").is_none());
    let (_, d_opt, c_opt) = wingo_core::temporal::parse_period_id("x-202\u{0666}111101");
    assert!(d_opt.is_none() && c_opt.is_none());
    assert_eq!(clean_period_cell("202\u{0666}.0").as_deref(), Some("202\u{0666}.0"));
}
