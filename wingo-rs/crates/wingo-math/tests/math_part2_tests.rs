use wingo_core::types::{CanonicalRecord, DrawColor, DrawSize};
use wingo_math::conformal::{ConformalAbstentionPolicy, SplitConformalClassifier};
use wingo_math::features::build_causal_feature_matrix;
use wingo_math::hedging::{compute_dual_leg_hedge, HedgeInput};
use wingo_math::hmm::WinGoRegimeHMM;
use wingo_math::markov::{MarkovHyperParams, MultiParamMarkovModel};
use wingo_math::ppm::PPMSuffixTree;
use wingo_math::scorecard::audit_records;
use wingo_math::sniper::{AuditRound, SniperParetoGate};

fn sample_digits() -> Vec<u8> {
    let base = [1u8, 6, 8, 7, 9, 5, 2, 0, 4, 8, 7, 6, 5, 9, 8, 7, 3, 2, 6, 8];
    let mut out = Vec::with_capacity(80);
    for _ in 0..4 {
        out.extend_from_slice(&base);
    }
    out
}

#[test]
fn hmm_and_ppm_match_python_golden() {
    let digits = sample_digits();
    let mut hmm = WinGoRegimeHMM::new();
    hmm.fit(&digits);
    let res = hmm.decode_regime(&digits);
    assert_eq!(res.active_regime, "MOMENTUM");
    assert_eq!(res.viterbi_state, "MOMENTUM");
    assert!((res.confidence - 0.5243).abs() < 1e-3);
    assert!((res.p_repeat - 0.5719).abs() < 1e-3);
    assert_eq!(res.current_streak, 2);

    let mut ppm = PPMSuffixTree::new(4, 0.5);
    ppm.fit(&digits);
    let probs = ppm.predict_proba(&digits[digits.len() - 4..]);
    assert!((probs[&1] - 0.4375).abs() < 1e-6);
    assert!((probs[&0] - 0.0625).abs() < 1e-6);
}

#[test]
fn markov_multi_step_horizon_matches_python() {
    let digits = sample_digits();
    let mut mk = MultiParamMarkovModel::new(MarkovHyperParams::default(), false);
    mk.fit_sequence(&digits, None, Some(false));
    let hor = mk.predict_horizon(Some(&digits), 3);
    assert_eq!(hor.len(), 3);
    assert_eq!(hor[0].predicted_digit, 7);
    assert_eq!(hor[0].predicted_size, "Big");
    assert_eq!(hor[0].predicted_color, "green");
    assert!((hor[0].big_prob - 0.62197616).abs() < 1e-5);
    assert_eq!(hor[0].effective_order, 5);

    assert_eq!(hor[1].predicted_digit, 8);
    assert!((hor[1].big_prob - 0.69861897).abs() < 1e-5);
    assert_eq!(hor[1].effective_order, 4);

    assert_eq!(hor[2].predicted_digit, 8);
    assert!((hor[2].big_prob - 0.69236837).abs() < 1e-5);
    assert_eq!(hor[2].effective_order, 3);
}

#[test]
fn conformal_sniper_and_hedging_match_python() {
    let mut cal = SplitConformalClassifier::new(0.10);
    let probs = vec![
        vec![0.8, 0.2],
        vec![0.7, 0.3],
        vec![0.6, 0.4],
        vec![0.55, 0.45],
        vec![0.9, 0.1],
        vec![0.75, 0.25],
        vec![0.65, 0.35],
        vec![0.85, 0.15],
        vec![0.52, 0.48],
        vec![0.68, 0.32],
    ];
    let y = vec![0usize, 0, 0, 1, 0, 0, 0, 0, 1, 0];
    cal.calibrate(&probs, &y).unwrap();
    assert!((cal.threshold - 0.45).abs() < 1e-6);
    let cset = cal.predict_set(&[0.88, 0.12]);
    assert_eq!(cset.set_size, 1);
    assert!(cset.prediction_set.contains(&0));
    let dec = ConformalAbstentionPolicy::new(0.58).evaluate(&cset);
    assert_eq!(dec.action, "BET");
    assert_eq!(dec.target_label, Some(0));

    let gate = SniperParetoGate::default();
    let ok = gate.evaluate(0.85, 1, 0.35, "Big", 0.72, None);
    assert!(ok.is_sniper_active);
    assert_eq!(ok.conviction_tier, "HIGH");
    assert_eq!(ok.recommended_action, "BET_BIG");

    let audits = vec![
        AuditRound { size_hit: Some(false), unit_pnl: None },
        AuditRound { size_hit: Some(false), unit_pnl: None },
        AuditRound { size_hit: Some(false), unit_pnl: None },
        AuditRound { size_hit: Some(false), unit_pnl: None },
        AuditRound { size_hit: Some(true), unit_pnl: None },
        AuditRound { size_hit: Some(true), unit_pnl: None },
    ];
    let tripped = gate.evaluate(0.92, 1, 0.20, "Big", 0.80, Some(&audits));
    assert!(!tripped.is_sniper_active);
    assert_eq!(tripped.conviction_tier, "STANDBY");
    assert_eq!(tripped.recommended_action, "CAPITAL_PRESERVED");

    let mut with_abstained = vec![AuditRound { size_hit: Some(true), unit_pnl: None }; 6];
    with_abstained.extend(vec![AuditRound { size_hit: None, unit_pnl: Some(0.0) }; 10]);
    let not_tripped = gate.evaluate(0.92, 1, 0.20, "Big", 0.80, Some(&with_abstained));
    assert!(not_tripped.is_sniper_active);

    let hedge = compute_dual_leg_hedge(
        &HedgeInput {
            predicted_size: "Big".into(),
            predicted_size_prob: 0.62,
            predicted_color: "Green".into(),
            predicted_color_prob: 0.48,
            top3_digits: vec![(7, 0.15), (9, 0.12), (5, 0.10)],
        },
        100.0,
        true,
        true,
    );
    assert_eq!(hedge.status, "ready");
    assert!((hedge.color_stake_inr - 52.08).abs() < 1e-2);
    assert!((hedge.total_hedged_outlay_inr - 167.08).abs() < 1e-2);
    assert!((hedge.full_strike_net_inr - 131.0).abs() < 1e-2);
    assert!((hedge.complete_miss_drawdown_inr + 167.08).abs() < 1e-2);
}

#[test]
fn causal_features_and_scorecard_match_python() {
    let digits = sample_digits();
    let records: Vec<CanonicalRecord> = digits[..60]
        .iter()
        .enumerate()
        .map(|(i, &d)| CanonicalRecord {
            channel_id: "30s".into(),
            period: format!("2026121501{:04}", 1000 + i),
            event_time_utc: None,
            number: d,
            big_small: DrawSize::from_digit(d).as_str().into(),
            colors: DrawColor::from_digit(d).as_str().into(),
            import_id: Some("test".into()),
        })
        .collect();
    let mat = build_causal_feature_matrix(&records, 40);
    assert_eq!(mat.rows.len(), 20);
    assert_eq!(mat.columns.len(), 64);

    let col_idx = |name: &str| mat.columns.iter().position(|c| c == name).unwrap();
    let r0 = &mat.rows[0];
    let r_last = mat.rows.last().unwrap();
    assert!((r0[col_idx("lag_1_num")] - 8.0).abs() < 1e-6);
    assert!((r0[col_idx("bs_streak_len")] - 2.0).abs() < 1e-6);
    assert!((r0[col_idx("color_streak_len")] + 3.0).abs() < 1e-6);
    assert!((r0[col_idx("roll_entropy_20")] - 3.1464393).abs() < 1e-4);
    assert!((r0[col_idx("ewma_digit_5")] - 5.991525).abs() < 1e-4);
    assert!((r0[col_idx("p_cond_bs_1")] - 0.7741935).abs() < 1e-5);
    assert!((r0[col_idx("fft_dom_power_32")] - 0.2531858).abs() < 1e-4);
    assert!((r_last[col_idx("fft_spectral_flatness_32")] - 0.4420930).abs() < 1e-4);

    let sc = audit_records(&records);
    assert!(sc.total_audited > 0);
}
