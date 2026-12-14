use rustfft::FftPlanner;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use wingo_core::temporal::{annotate_contiguity, sort_key_for_period};
use wingo_core::types::CanonicalRecord;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CausalFeatureMatrix {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<f64>>,
    pub y_bs: Vec<u8>,
    pub y_digit: Vec<u8>,
    pub y_color: Vec<String>,
    pub periods: Vec<String>,
    pub gap_count: usize,
}

const FEATURE_COLUMNS: [&str; 64] = [
    "lag_1_num",
    "lag_2_num",
    "lag_3_num",
    "lag_4_num",
    "lag_5_num",
    "lag_1_bs",
    "lag_2_bs",
    "lag_3_bs",
    "lag_1_green",
    "lag_1_violet",
    "lag_1_parity",
    "delta_lag1_lag2",
    "bs_streak_len",
    "color_streak_len",
    "alternation_rate_10",
    "alternation_rate_20",
    "roll_big_ratio_10",
    "roll_big_ratio_25",
    "roll_big_ratio_50",
    "roll_mean_digit_10",
    "roll_std_digit_10",
    "roll_mean_digit_25",
    "roll_green_ratio_10",
    "roll_violet_ratio_20",
    "roll_entropy_20",
    "omission_big",
    "omission_small",
    "omission_violet",
    "max_digit_omission",
    "ewma_digit_5",
    "seq_mod_10",
    "seq_mod_2",
    "p_cond_bs_1",
    "p_cond_bs_2",
    "p_cond_bs_3",
    "p_cond_bs_4",
    "bs_streak_hazard",
    "alternation_rate_5",
    "ewma_bs_3",
    "ewma_bs_12",
    "ewma_bs_cross",
    "bs_z_dev_25",
    "gap_since_prev",
    "contig_5",
    "lag_1_bit0",
    "lag_1_bit1",
    "lag_1_bit2",
    "lag_1_bit3",
    "lag_1_hamming",
    "xor_hamming_1_2",
    "fft_dom_power_32",
    "fft_spectral_flatness_32",
    "fourier_sin_1",
    "fourier_cos_1",
    "fourier_sin_2",
    "fourier_cos_2",
    "fourier_sin_4",
    "fourier_cos_4",
    "fourier_sin_8",
    "fourier_cos_8",
    "fourier_sin_24",
    "fourier_cos_24",
    "fourier_sin_48",
    "fourier_cos_48",
];

fn shifted_rolling_mean(series: &[f64], window: usize) -> Vec<f64> {
    let n = series.len();
    let mut out = vec![0.0f64; n];
    if window == 0 || n <= window {
        return out;
    }
    let mut running = 0.0f64;
    for &val in series.iter().take(window) {
        running += val;
    }
    out[window] = running / window as f64;
    for i in (window + 1)..n {
        running += series[i - 1] - series[i - 1 - window];
        out[i] = running / window as f64;
    }
    out
}

fn shifted_rolling_std(series: &[f64], window: usize) -> Vec<f64> {
    let n = series.len();
    let mut out = vec![0.0f64; n];
    if window <= 1 || n <= window {
        return out;
    }
    for i in window..n {
        let slice = &series[i - window..i];
        let mean = slice.iter().sum::<f64>() / window as f64;
        let var = slice.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (window - 1) as f64;
        out[i] = var.max(0.0).sqrt();
    }
    out
}

fn shifted_ewm(series: &[f64], span: usize) -> Vec<f64> {
    let n = series.len();
    let mut out = vec![0.0f64; n];
    if n < 2 {
        return out;
    }
    let alpha = 2.0 / (span as f64 + 1.0);
    out[1] = series[0];
    for i in 2..n {
        out[i] = alpha * series[i - 1] + (1.0 - alpha) * out[i - 1];
    }
    out
}

pub fn build_causal_feature_matrix(records: &[CanonicalRecord], warmup_in: usize) -> CausalFeatureMatrix {
    let valid: Vec<&CanonicalRecord> = records.iter().filter(|r| r.number <= 9).collect();
    if valid.is_empty() {
        return CausalFeatureMatrix {
            columns: FEATURE_COLUMNS.iter().map(|s| (*s).to_string()).collect(),
            rows: Vec::new(),
            y_bs: Vec::new(),
            y_digit: Vec::new(),
            y_color: Vec::new(),
            periods: Vec::new(),
            gap_count: 0,
        };
    }

    let mut ordered: Vec<CanonicalRecord> = valid.into_iter().cloned().collect();
    ordered.sort_by_key(|r| (r.channel_id.clone(), sort_key_for_period(&r.period)));

    let n = ordered.len();
    let warmup = if n <= warmup_in + 5 {
        (n / 4).clamp(5, 20).min(n)
    } else {
        warmup_in
    };

    let cont = annotate_contiguity(&ordered);
    let is_contig_step = cont.is_contiguous_prev;
    let nums: Vec<u8> = ordered.iter().map(|r| r.number.min(9)).collect();
    let bs: Vec<u8> = nums.iter().map(|&d| u8::from(d >= 5)).collect();
    let is_green: Vec<f64> = nums
        .iter()
        .map(|&d| f64::from(matches!(d, 1 | 3 | 5 | 7 | 9)))
        .collect();
    let is_violet: Vec<f64> = nums
        .iter()
        .map(|&d| f64::from(d == 0 || d == 5))
        .collect();
    let s_num: Vec<f64> = nums.iter().map(|&d| f64::from(d)).collect();
    let s_bs: Vec<f64> = bs.iter().map(|&b| f64::from(b)).collect();
    let s_parity: Vec<f64> = nums.iter().map(|&d| f64::from(d % 2)).collect();

    let mut contig_run_before = vec![0.0f64; n];
    let mut bs_streak = vec![0.0f64; n];
    let mut color_streak = vec![0.0f64; n];
    let mut om_big = vec![0.0f64; n];
    let mut om_small = vec![0.0f64; n];
    let mut om_violet = vec![0.0f64; n];
    let mut max_digit_om = vec![0.0f64; n];
    let mut p_cond_bs_1 = vec![0.5f64; n];
    let mut p_cond_bs_2 = vec![0.5f64; n];
    let mut p_cond_bs_3 = vec![0.5f64; n];
    let mut p_cond_bs_4 = vec![0.5f64; n];
    let mut bs_streak_hazard = vec![0.5f64; n];
    let mut gap_since_prev: Vec<f64> = is_contig_step.iter().map(|&c| if c { 0.0 } else { 1.0 }).collect();
    gap_since_prev[0] = 0.0;

    let mut c_bs1 = [[0.0f64; 2]; 2];
    let mut c_bs2 = [[0.0f64; 2]; 4];
    let mut c_bs3 = [[0.0f64; 2]; 8];
    let mut c_bs4 = [[0.0f64; 2]; 16];
    let mut run_break_hist: HashMap<usize, (usize, usize)> = HashMap::new();

    let mut cur_bs_run: i64 = 0;
    let mut cur_col_run: i64 = 0;
    let mut cur_contig_streak: isize = 0;
    let mut last_big_idx: isize = -1;
    let mut last_small_idx: isize = -1;
    let mut last_violet_idx: isize = -1;
    let mut last_digit_idx = [-1isize; 10];

    for i in 0..n {
        let channel_changed = i > 0 && ordered[i].channel_id != ordered[i - 1].channel_id;
        if i == 0 || !is_contig_step[i] || channel_changed {
            cur_bs_run = 0;
            cur_col_run = 0;
            cur_contig_streak = 0;
            if i > 0 && (!is_contig_step[i] || channel_changed) {
                last_big_idx = -1;
                last_small_idx = -1;
                last_violet_idx = -1;
                last_digit_idx = [-1; 10];
            }
            if channel_changed {
                c_bs1 = [[0.0; 2]; 2];
                c_bs2 = [[0.0; 2]; 4];
                c_bs3 = [[0.0; 2]; 8];
                c_bs4 = [[0.0; 2]; 16];
                run_break_hist.clear();
            }
        }

        let ii = i as isize;
        contig_run_before[i] = cur_contig_streak as f64;
        bs_streak[i] = cur_bs_run as f64;
        color_streak[i] = cur_col_run as f64;
        om_big[i] = if last_big_idx >= 0 {
            (ii - 1 - last_big_idx) as f64
        } else {
            ii.min(cur_contig_streak) as f64
        };
        om_small[i] = if last_small_idx >= 0 {
            (ii - 1 - last_small_idx) as f64
        } else {
            ii.min(cur_contig_streak) as f64
        };
        om_violet[i] = if last_violet_idx >= 0 {
            (ii - 1 - last_violet_idx) as f64
        } else {
            ii.min(cur_contig_streak) as f64
        };
        if i > 0 && cur_contig_streak > 0 {
            let max_gap = last_digit_idx
                .iter()
                .map(|&idx_d| if idx_d >= 0 { ii - 1 - idx_d } else { cur_contig_streak })
                .max()
                .unwrap_or(0);
            max_digit_om[i] = max_gap as f64;
        }

        let abs_run = cur_bs_run.unsigned_abs() as usize;
        let (c_cont, c_brk) = run_break_hist.get(&abs_run).copied().unwrap_or((1, 1));
        bs_streak_hazard[i] = (c_brk as f64 + 1.0) / ((c_cont + c_brk) as f64 + 2.0);

        if cur_contig_streak >= 1 && i >= 1 {
            let idx1 = bs[i - 1] as usize;
            p_cond_bs_1[i] = (c_bs1[idx1][1] + 2.0) / (c_bs1[idx1][0] + c_bs1[idx1][1] + 4.0);
        }
        if cur_contig_streak >= 2 && i >= 2 {
            let idx2 = ((bs[i - 2] as usize) << 1) | (bs[i - 1] as usize);
            p_cond_bs_2[i] = (c_bs2[idx2][1] + 2.0) / (c_bs2[idx2][0] + c_bs2[idx2][1] + 4.0);
        }
        if cur_contig_streak >= 3 && i >= 3 {
            let idx3 = ((bs[i - 3] as usize) << 2)
                | ((bs[i - 2] as usize) << 1)
                | (bs[i - 1] as usize);
            p_cond_bs_3[i] = (c_bs3[idx3][1] + 2.0) / (c_bs3[idx3][0] + c_bs3[idx3][1] + 4.0);
        }
        if cur_contig_streak >= 4 && i >= 4 {
            let idx4 = ((bs[i - 4] as usize) << 3)
                | ((bs[i - 3] as usize) << 2)
                | ((bs[i - 2] as usize) << 1)
                | (bs[i - 1] as usize);
            p_cond_bs_4[i] = (c_bs4[idx4][1] + 2.0) / (c_bs4[idx4][0] + c_bs4[idx4][1] + 4.0);
        }

        // Update trackers strictly AFTER filling row i
        let cur_b = bs[i] as usize;
        if cur_contig_streak >= 1 && i >= 1 {
            let idx1 = bs[i - 1] as usize;
            c_bs1[idx1][cur_b] += 1.0;
        }
        if cur_contig_streak >= 2 && i >= 2 {
            let idx2 = ((bs[i - 2] as usize) << 1) | (bs[i - 1] as usize);
            c_bs2[idx2][cur_b] += 1.0;
        }
        if cur_contig_streak >= 3 && i >= 3 {
            let idx3 = ((bs[i - 3] as usize) << 2)
                | ((bs[i - 2] as usize) << 1)
                | (bs[i - 1] as usize);
            c_bs3[idx3][cur_b] += 1.0;
        }
        if cur_contig_streak >= 4 && i >= 4 {
            let idx4 = ((bs[i - 4] as usize) << 3)
                | ((bs[i - 3] as usize) << 2)
                | ((bs[i - 2] as usize) << 1)
                | (bs[i - 1] as usize);
            c_bs4[idx4][cur_b] += 1.0;
        }

        if i > 0 && is_contig_step[i] {
            let same_dir = (cur_bs_run > 0 && bs[i] == 1) || (cur_bs_run < 0 && bs[i] == 0);
            let entry = run_break_hist.entry(abs_run).or_insert((0, 0));
            if same_dir {
                entry.0 += 1;
            } else {
                entry.1 += 1;
            }
        }

        if bs[i] == 1 {
            cur_bs_run = if cur_bs_run > 0 { cur_bs_run + 1 } else { 1 };
            last_big_idx = ii;
        } else {
            cur_bs_run = if cur_bs_run < 0 { cur_bs_run - 1 } else { -1 };
            last_small_idx = ii;
        }

        if is_green[i] == 1.0 {
            cur_col_run = if cur_col_run > 0 { cur_col_run + 1 } else { 1 };
        } else {
            cur_col_run = if cur_col_run < 0 { cur_col_run - 1 } else { -1 };
        }
        if is_violet[i] == 1.0 {
            last_violet_idx = ii;
        }
        last_digit_idx[nums[i] as usize] = ii;
        cur_contig_streak += 1;
    }

    let mut bs_alt = vec![0.0f64; n];
    for i in 1..n {
        if is_contig_step[i] && bs[i] != bs[i - 1] {
            bs_alt[i] = 1.0;
        }
    }

    let alt_10 = shifted_rolling_mean(&bs_alt, 10);
    let alt_20 = shifted_rolling_mean(&bs_alt, 20);
    let alt_5 = shifted_rolling_mean(&bs_alt, 5);
    let roll_big_10 = shifted_rolling_mean(&s_bs, 10);
    let roll_big_25 = shifted_rolling_mean(&s_bs, 25);
    let roll_big_50 = shifted_rolling_mean(&s_bs, 50);
    let roll_mean_d10 = shifted_rolling_mean(&s_num, 10);
    let roll_std_d10 = shifted_rolling_std(&s_num, 10);
    let roll_mean_d25 = shifted_rolling_mean(&s_num, 25);
    let roll_green_10 = shifted_rolling_mean(&is_green, 10);
    let roll_violet_20 = shifted_rolling_mean(&is_violet, 20);
    let ewma_d5 = shifted_ewm(&s_num, 5);
    let ewma_bs3 = shifted_ewm(&s_bs, 3);
    let ewma_bs12 = shifted_ewm(&s_bs, 12);

    // Trailing Shannon entropy W=20
    let max_ent = 10.0f64.log2();
    let mut roll_entropy = vec![max_ent; n];
    if n > 20 {
        let mut counts = [0usize; 10];
        for k in 0..20 {
            counts[nums[k] as usize] += 1;
        }
        for i in 20..n {
            if i > 20 {
                counts[nums[i - 1] as usize] += 1;
                counts[nums[i - 21] as usize] -= 1;
            }
            if contig_run_before[i] >= 20.0 {
                let mut h = 0.0f64;
                for &c in &counts {
                    if c > 0 {
                        let p = c as f64 / 20.0;
                        h -= p * p.max(1e-12).log2();
                    }
                }
                roll_entropy[i] = h;
            }
        }
    }

    // FFT W=32 spectral dominance & flatness
    let mut fft_dom_power = vec![0.1f64; n];
    let mut fft_flatness = vec![0.5f64; n];
    if n > 32 {
        let mut planner = FftPlanner::<f64>::new();
        let fft = planner.plan_fft_forward(32);
        let mut buf = vec![rustfft::num_complex::Complex::new(0.0, 0.0); 32];
        for i in 32..n {
            if contig_run_before[i] >= 32.0 {
                let slice = &s_num[i - 32..i];
                let mean = slice.iter().sum::<f64>() / 32.0;
                for (k, &v) in slice.iter().enumerate() {
                    buf[k] = rustfft::num_complex::Complex::new(v - mean, 0.0);
                }
                fft.process(&mut buf);
                // rfft non-DC positive bins 1..=16 (match numpy.fft.rfft(32)[:, 1:])
                let mut psd = [0.0f64; 16];
                let mut psd_sum = 0.0;
                let mut max_psd = 0.0f64;
                let mut log_sum = 0.0f64;
                for (b, slot) in psd.iter_mut().enumerate() {
                    let c = buf[b + 1];
                    let p = c.re * c.re + c.im * c.im;
                    *slot = p;
                    psd_sum += p;
                    if p > max_psd {
                        max_psd = p;
                    }
                    log_sum += p.max(1e-9).ln();
                }
                let denom = psd_sum.max(1e-9);
                fft_dom_power[i] = max_psd / denom;
                let geo = (log_sum / 16.0).exp();
                let arith = (psd_sum / 16.0).max(1e-9);
                fft_flatness[i] = (geo / arith).clamp(0.0, 1.0);
            }
        }
    }

    let mut rows = Vec::with_capacity(n.saturating_sub(warmup));
    let mut y_bs = Vec::with_capacity(n.saturating_sub(warmup));
    let mut y_digit = Vec::with_capacity(n.saturating_sub(warmup));
    let mut y_color = Vec::with_capacity(n.saturating_sub(warmup));
    let mut periods = Vec::with_capacity(n.saturating_sub(warmup));

    for i in warmup..n {
        let cr = contig_run_before[i];
        let lag1_n = if cr >= 1.0 { s_num[i - 1] } else { 4.5 };
        let lag2_n = if cr >= 2.0 { s_num[i - 2] } else { 4.5 };
        let lag3_n = if cr >= 3.0 { s_num[i - 3] } else { 4.5 };
        let lag4_n = if cr >= 4.0 { s_num[i - 4] } else { 4.5 };
        let lag5_n = if cr >= 5.0 { s_num[i - 5] } else { 4.5 };
        let lag1_b = if cr >= 1.0 { s_bs[i - 1] } else { 0.5 };
        let lag2_b = if cr >= 2.0 { s_bs[i - 2] } else { 0.5 };
        let lag3_b = if cr >= 3.0 { s_bs[i - 3] } else { 0.5 };
        let lag1_g = if cr >= 1.0 { is_green[i - 1] } else { 0.5 };
        let lag1_v = if cr >= 1.0 { is_violet[i - 1] } else { 0.2 };
        let lag1_p = if cr >= 1.0 { s_parity[i - 1] } else { 0.5 };
        let delta_12 = if cr >= 2.0 { lag1_n - lag2_n } else { 0.0 };

        let prev1 = nums[(i + n - 1) % n];
        let prev2 = nums[(i + n - 2) % n];
        let b0 = if cr >= 1.0 { f64::from(prev1 & 1) } else { 0.5 };
        let b1 = if cr >= 1.0 { f64::from((prev1 >> 1) & 1) } else { 0.4 };
        let b2 = if cr >= 1.0 { f64::from((prev1 >> 2) & 1) } else { 0.4 };
        let b3 = if cr >= 1.0 { f64::from((prev1 >> 3) & 1) } else { 0.2 };
        let xor_pop = if cr >= 2.0 {
            f64::from((prev1 ^ prev2).count_ones())
        } else {
            1.8
        };

        let day_slot = ((i as f64) % 2880.0) / 2880.0;
        let two_pi = 2.0 * std::f64::consts::PI * day_slot;
        let bs_z_25 = if i >= 25 { (roll_big_25[i] - 0.5) * 10.0 } else { 0.0 };

        rows.push(vec![
            lag1_n,
            lag2_n,
            lag3_n,
            lag4_n,
            lag5_n,
            lag1_b,
            lag2_b,
            lag3_b,
            lag1_g,
            lag1_v,
            lag1_p,
            delta_12,
            bs_streak[i],
            color_streak[i],
            alt_10[i],
            alt_20[i],
            roll_big_10[i],
            roll_big_25[i],
            roll_big_50[i],
            roll_mean_d10[i],
            roll_std_d10[i],
            roll_mean_d25[i],
            roll_green_10[i],
            roll_violet_20[i],
            roll_entropy[i],
            om_big[i],
            om_small[i],
            om_violet[i],
            max_digit_om[i],
            ewma_d5[i],
            (i % 10) as f64,
            (i % 2) as f64,
            p_cond_bs_1[i],
            p_cond_bs_2[i],
            p_cond_bs_3[i],
            p_cond_bs_4[i],
            bs_streak_hazard[i],
            alt_5[i],
            ewma_bs3[i],
            ewma_bs12[i],
            ewma_bs3[i] - ewma_bs12[i],
            bs_z_25,
            gap_since_prev[i],
            if cr >= 5.0 { 1.0 } else { 0.0 },
            b0,
            b1,
            b2,
            b3,
            b0 + b1 + b2 + b3,
            xor_pop,
            fft_dom_power[i],
            fft_flatness[i],
            two_pi.sin(),
            two_pi.cos(),
            (2.0 * two_pi).sin(),
            (2.0 * two_pi).cos(),
            (4.0 * two_pi).sin(),
            (4.0 * two_pi).cos(),
            (8.0 * two_pi).sin(),
            (8.0 * two_pi).cos(),
            (24.0 * two_pi).sin(),
            (24.0 * two_pi).cos(),
            (48.0 * two_pi).sin(),
            (48.0 * two_pi).cos(),
        ]);

        let d = nums[i];
        y_bs.push(bs[i]);
        y_digit.push(d);
        let col = if d == 0 || d == 5 {
            "violet"
        } else if matches!(d, 1 | 3 | 7 | 9) {
            "green"
        } else {
            "red"
        };
        y_color.push(col.into());
        periods.push(ordered[i].period.clone());
    }

    let gap_count = is_contig_step.iter().skip(1).filter(|&&c| !c).count();
    CausalFeatureMatrix {
        columns: FEATURE_COLUMNS.iter().map(|s| (*s).to_string()).collect(),
        rows,
        y_bs,
        y_digit,
        y_color,
        periods,
        gap_count,
    }
}
