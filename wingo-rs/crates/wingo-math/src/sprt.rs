fn log_add_exp(a: f64, b: f64) -> f64 {
    let m = a.max(b);
    let min_v = a.min(b);
    m + ((min_v - m).exp()).ln_1p()
}

pub fn wald_sprt_llr(
    x: &[u8],
    p0: f64,
    p1: f64,
    alpha: f64,
    beta: f64,
) -> Option<(f64, Vec<f64>, f64, f64)> {
    if x.len() < 10 {
        return None;
    }
    let delta = (p1 - p0).abs().max(1e-4);
    let p_hi = (p0 + delta).min(0.9999);
    let p_lo = (p0 - delta).max(0.0001);

    let upper_a = ((1.0 - beta) / alpha).ln();
    let lower_b = (beta / (1.0 - alpha)).ln();

    let s1_hi = (p_hi / p0).ln();
    let s0_hi = ((1.0 - p_hi) / (1.0 - p0)).ln();
    let s1_lo = (p_lo / p0).ln();
    let s0_lo = ((1.0 - p_lo) / (1.0 - p0)).ln();

    let ln2 = 2.0f64.ln();
    let mut llr_hi = 0.0f64;
    let mut llr_lo = 0.0f64;
    let mut traj = Vec::with_capacity(x.len());
    for &v in x {
        if v != 0 {
            llr_hi += s1_hi;
            llr_lo += s1_lo;
        } else {
            llr_hi += s0_hi;
            llr_lo += s0_lo;
        }
        traj.push(log_add_exp(llr_hi, llr_lo) - ln2);
    }
    let current = *traj.last()?;
    Some((current, traj, upper_a, lower_b))
}
