fn erfc_approx(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let tau = t
        * (-z * z - 1.26551223
            + t * (1.00002368
                + t * (0.37409196
                    + t * (0.09678418
                        + t * (-0.18628806
                            + t * (0.27886807
                                + t * (-1.13520398
                                    + t * (1.48851587
                                        + t * (-0.82215223 + t * 0.17087277)))))))))
            .exp();
    if x >= 0.0 { tau } else { 2.0 - tau }
}

pub fn mt19937_temper(mut y: u32) -> u32 {
    y ^= y >> 11;
    y ^= (y << 7) & 0x9D2C_5680;
    y ^= (y << 15) & 0xEFC6_0000;
    y ^= y >> 18;
    y
}

fn undo_right_shift_xor(val: u32, shift: u32) -> u32 {
    let mut res = 0u32;
    for i in 0..32u32 {
        let mask = 1u32 << (31 - i);
        if i < shift {
            res |= val & mask;
        } else {
            res |= (val ^ (res >> shift)) & mask;
        }
    }
    res
}

fn undo_left_shift_xor_mask(val: u32, shift: u32, magic: u32) -> u32 {
    let mut res = 0u32;
    for i in 0..32u32 {
        let mask = 1u32 << i;
        if i < shift {
            res |= val & mask;
        } else {
            res |= (val ^ ((res << shift) & magic)) & mask;
        }
    }
    res
}

pub fn mt19937_untemper(mut y: u32) -> u32 {
    y ^= y >> 18;
    y ^= (y << 15) & 0xEFC6_0000;
    y = undo_left_shift_xor_mask(y, 7, 0x9D2C_5680);
    undo_right_shift_xor(y, 11)
}

pub fn untemper_624(outputs: &[u32]) -> Result<Vec<u32>, String> {
    if outputs.len() < 624 {
        return Err(format!(
            "MT19937 state reconstruction requires >= 624 outputs, got {}",
            outputs.len()
        ));
    }
    Ok(outputs[..624].iter().map(|&v| mt19937_untemper(v)).collect())
}

pub fn monobit_p_value(bits: &[u8]) -> f64 {
    let n = bits.len();
    if n < 10 {
        return 1.0;
    }
    let s_obs: f64 = bits
        .iter()
        .map(|&b| if b != 0 { 1.0 } else { -1.0 })
        .sum::<f64>()
        .abs();
    let s_calc = s_obs / (n as f64).sqrt();
    erfc_approx(s_calc / std::f64::consts::SQRT_2)
}

pub fn runs_p_value(bits: &[u8]) -> f64 {
    let n = bits.len();
    if n < 10 {
        return 1.0;
    }
    let ones: usize = bits.iter().filter(|&&b| b != 0).count();
    let pi = ones as f64 / (n as f64);
    if (pi - 0.5).abs() >= (2.0 / (n as f64).sqrt()) {
        return 0.0;
    }
    let mut runs = 1usize;
    for w in bits.windows(2) {
        if (w[0] != 0) != (w[1] != 0) {
            runs += 1;
        }
    }
    let num = ((runs as f64) - 2.0 * (n as f64) * pi * (1.0 - pi)).abs();
    let den = 2.0 * (2.0 * (n as f64)).sqrt() * pi * (1.0 - pi);
    if den == 0.0 {
        0.0
    } else {
        erfc_approx(num / den)
    }
}

pub fn approximate_entropy(seq: &[f64], m: usize, r: f64) -> f64 {
    let n = seq.len();
    if m < 1 || n < 15.max(m + 2) {
        return 1.0;
    }
    let mean = seq.iter().sum::<f64>() / (n as f64);
    let var = seq.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / (n as f64);
    let mut std = var.sqrt();
    if std <= 1e-9 {
        std = 1.0;
    }
    let threshold = r * std;

    let phi = |order: usize| -> f64 {
        if n < order {
            return 0.0;
        }
        let k = n - order + 1;
        let mut sum_log = 0.0f64;
        for i in 0..k {
            let mut count = 0usize;
            for j in 0..k {
                let mut ok = true;
                for offset in 0..order {
                    if (seq[i + offset] - seq[j + offset]).abs() > threshold {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    count += 1;
                }
            }
            if count > 0 {
                sum_log += ((count as f64) / (k as f64)).ln();
            }
        }
        sum_log / (k as f64)
    };

    (phi(m) - phi(m + 1)).abs()
}
