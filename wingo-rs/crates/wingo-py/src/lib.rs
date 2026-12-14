use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use wingo_core::security::validate_external_url;
use wingo_core::temporal::{advance_yaarwin_period, parse_yaarwin_period};
use wingo_math::complexity::{lz76_count, sample_entropy_segments};
use wingo_math::hedging::{compute_dual_leg_hedge, HedgeInput};
use wingo_math::hmm::WinGoRegimeHMM;
use wingo_math::markov::{MarkovHyperParams, MultiParamMarkovModel};
use wingo_math::prng::mt19937_temper;
use wingo_math::randomness::chi_square_uniformity;
use wingo_math::sniper::{AuditRound, SniperParetoGate};

#[pyfunction]
fn parse_yaarwin_period_py(period: &str) -> Option<(String, String, u32, u32)> {
    parse_yaarwin_period(period).map(|p| {
        (
            p.draw_date.format("%Y-%m-%d").to_string(),
            p.series_code,
            p.draw_index,
            p.daily_max_draws,
        )
    })
}

#[pyfunction]
fn advance_yaarwin_period_py(period: &str, steps: i64) -> Option<String> {
    advance_yaarwin_period(period, steps)
}

#[pyfunction]
fn validate_external_url_py(url: &str, allow_localhost: bool) -> bool {
    validate_external_url(url, allow_localhost)
}

#[pyfunction]
fn mt19937_temper_py(state: u32) -> u32 {
    mt19937_temper(state)
}

#[pyfunction]
fn lz76_count_py(s: &str) -> (usize, Vec<usize>) {
    lz76_count(s.as_bytes())
}

#[pyfunction]
fn sample_entropy_from_segments_py(
    segments: Vec<Vec<f64>>,
    m: usize,
    r_tol: f64,
) -> (usize, usize, Option<f64>) {
    let slices: Vec<&[f64]> = segments.iter().map(Vec::as_slice).collect();
    let res = sample_entropy_segments(&slices, m, r_tol);
    (res.matching_m, res.matching_m_plus_1, res.sample_entropy)
}

#[pyfunction]
fn decode_hmm_regime_json(digits: Vec<u8>) -> PyResult<String> {
    let mut hmm = WinGoRegimeHMM::new();
    hmm.fit(&digits);
    let res = hmm.decode_regime(&digits);
    serde_json::to_string(&res).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn predict_markov_horizon_json(digits: Vec<u8>, steps: usize) -> PyResult<String> {
    let mut mk = MultiParamMarkovModel::new(MarkovHyperParams::default(), false);
    mk.fit_sequence(&digits, None, Some(false));
    let hor = mk.predict_horizon(Some(&digits), steps);
    serde_json::to_string(&hor).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn compute_dual_leg_hedge_json(
    pred_size: String,
    p_size: f64,
    pred_color: String,
    p_color: f64,
    top3: Vec<(u8, f64)>,
    base_stake: f64,
) -> PyResult<String> {
    let res = compute_dual_leg_hedge(
        &HedgeInput {
            predicted_size: pred_size,
            predicted_size_prob: p_size,
            predicted_color: pred_color,
            predicted_color_prob: p_color,
            top3_digits: top3,
        },
        base_stake,
        true,
        true,
    );
    serde_json::to_string(&res).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn sniper_gate_evaluate_json(
    consensus_ratio: f64,
    conformal_set_size: usize,
    entropy_score: f64,
    predicted_side: &str,
    model_confidence: f64,
    recent_hits: Option<Vec<bool>>,
) -> PyResult<String> {
    let gate = SniperParetoGate::default();
    let audits: Option<Vec<AuditRound>> = recent_hits.map(|v| {
        v.into_iter()
            .map(|h| AuditRound {
                size_hit: Some(h),
                unit_pnl: None,
            })
            .collect()
    });
    let res = gate.evaluate(
        consensus_ratio,
        conformal_set_size,
        entropy_score,
        predicted_side,
        model_confidence,
        audits.as_deref(),
    );
    serde_json::to_string(&res).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn chi_square_uniformity_py(digits: Vec<u8>) -> Option<(f64, Vec<u64>)> {
    chi_square_uniformity(&digits).map(|(stat, counts)| (stat, counts.to_vec()))
}

#[pymodule]
fn wingo_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(parse_yaarwin_period_py, m)?)?;
    m.add_function(wrap_pyfunction!(advance_yaarwin_period_py, m)?)?;
    m.add_function(wrap_pyfunction!(validate_external_url_py, m)?)?;
    m.add_function(wrap_pyfunction!(mt19937_temper_py, m)?)?;
    m.add_function(wrap_pyfunction!(lz76_count_py, m)?)?;
    m.add_function(wrap_pyfunction!(sample_entropy_from_segments_py, m)?)?;
    m.add_function(wrap_pyfunction!(decode_hmm_regime_json, m)?)?;
    m.add_function(wrap_pyfunction!(predict_markov_horizon_json, m)?)?;
    m.add_function(wrap_pyfunction!(compute_dual_leg_hedge_json, m)?)?;
    m.add_function(wrap_pyfunction!(sniper_gate_evaluate_json, m)?)?;
    m.add_function(wrap_pyfunction!(chi_square_uniformity_py, m)?)?;
    Ok(())
}
