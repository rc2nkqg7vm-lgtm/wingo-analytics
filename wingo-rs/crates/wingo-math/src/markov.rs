use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MarkovHyperParams {
    pub max_order: usize,
    pub alpha: f64,
    pub decay_halflife: usize,
    pub temperature: f64,
    pub order_power: f64,
}

impl Default for MarkovHyperParams {
    fn default() -> Self {
        Self {
            max_order: 5,
            alpha: 1.25,
            decay_halflife: 600,
            temperature: 1.0,
            order_power: 1.15,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationReport {
    pub n_draws: usize,
    pub evaluated_constant_sets: usize,
    pub best_val_log_loss: Option<f64>,
    pub max_order: usize,
    pub alpha: f64,
    pub decay_halflife: usize,
    pub temperature: f64,
    pub unique_order_contexts: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HorizonForecast {
    pub step: usize,
    pub digit_probs: [f64; 10],
    pub big_prob: f64,
    pub small_prob: f64,
    pub red_prob: f64,
    pub green_prob: f64,
    pub violet_prob: f64,
    pub predicted_digit: u8,
    pub predicted_size: String,
    pub predicted_color: String,
    pub context_n_obs: f64,
    pub effective_order: usize,
    pub order_support: BTreeMap<usize, f64>,
}

fn softmax_10(logits: &[f64; 10], temperature: f64) -> [f64; 10] {
    let t = temperature.max(0.05);
    let mut scaled = [0.0f64; 10];
    let mut max_v = f64::NEG_INFINITY;
    for i in 0..10 {
        scaled[i] = logits[i] / t;
        if scaled[i] > max_v {
            max_v = scaled[i];
        }
    }
    let mut exp_v = [0.0f64; 10];
    let mut sum = 0.0;
    for i in 0..10 {
        exp_v[i] = (scaled[i] - max_v).clamp(-30.0, 30.0).exp();
        sum += exp_v[i];
    }
    let denom = sum.max(1e-12);
    for v in &mut exp_v {
        *v /= denom;
    }
    exp_v
}

fn softmax_2(logits: &[f64; 2], temperature: f64) -> [f64; 2] {
    let t = temperature.max(0.05);
    let s0 = logits[0] / t;
    let s1 = logits[1] / t;
    let m = s0.max(s1);
    let e0 = (s0 - m).clamp(-30.0, 30.0).exp();
    let e1 = (s1 - m).clamp(-30.0, 30.0).exp();
    let denom = (e0 + e1).max(1e-12);
    [e0 / denom, e1 / denom]
}

fn digit_probs_to_derived(digit_probs: &[f64; 10]) -> (f64, f64, f64, f64, f64) {
    let mut p = [0.0f64; 10];
    let mut sum = 0.0;
    for i in 0..10 {
        p[i] = digit_probs[i].clamp(1e-6, 1.0);
        sum += p[i];
    }
    let denom = sum.max(1e-12);
    for v in &mut p {
        *v /= denom;
    }
    let p_small: f64 = p[0..5].iter().sum();
    let p_big: f64 = p[5..10].iter().sum();
    let p_red = p[0] + p[2] + p[4] + p[6] + p[8];
    let p_green = p[1] + p[3] + p[5] + p[7] + p[9];
    let p_violet = p[0] + p[5];
    (p_big, p_small, p_red, p_green, p_violet)
}

type DigitTables = Vec<HashMap<Vec<u8>, [f64; 10]>>;
type BsTables = Vec<HashMap<Vec<u8>, [f64; 2]>>;

pub struct MultiParamMarkovModel {
    pub params: MarkovHyperParams,
    pub calibrate_constants: bool,
    digit_history: Vec<u8>,
    digit_tables: DigitTables,
    bs_tables: BsTables,
    digit_marginal: [f64; 10],
    bs_marginal: [f64; 2],
    has_sequence_tables: bool,
}

impl MultiParamMarkovModel {
    pub fn new(params: MarkovHyperParams, calibrate_constants: bool) -> Self {
        Self {
            params,
            calibrate_constants,
            digit_history: Vec::new(),
            digit_tables: Vec::new(),
            bs_tables: Vec::new(),
            digit_marginal: [0.1; 10],
            bs_marginal: [0.5; 2],
            has_sequence_tables: false,
        }
    }

    fn build_tables(
        digits: &[u8],
        params: MarkovHyperParams,
        contiguous_step: Option<&[bool]>,
    ) -> (DigitTables, BsTables, [f64; 10], [f64; 2]) {
        let k = params.max_order.max(1);
        let mut digit_tables: DigitTables = (0..=k).map(|_| HashMap::new()).collect();
        let mut bs_tables: BsTables = (0..=k).map(|_| HashMap::new()).collect();
        let mut digit_marg = [0.0f64; 10];
        let mut bs_marg = [0.0f64; 2];

        let n = digits.len();
        if n == 0 {
            return (digit_tables, bs_tables, [0.1; 10], [0.5; 2]);
        }

        let hl = (params.decay_halflife as f64).max(20.0);
        let ln2 = std::f64::consts::LN_2;
        let bs_seq: Vec<u8> = digits.iter().map(|&d| u8::from(d >= 5)).collect();

        for idx in 0..n {
            let d = digits[idx] as usize;
            if d > 9 {
                continue;
            }
            let age = (n - 1 - idx) as f64;
            let w = (-ln2 * age / hl).exp();
            let b = bs_seq[idx] as usize;
            digit_marg[d] += w;
            bs_marg[b] += w;

            for order in 1..=k {
                if idx < order {
                    continue;
                }
                if let Some(contig) = contiguous_step
                    && contig.len() == n
                    && !contig[idx - order + 1..=idx].iter().all(|&c| c)
                {
                    continue;
                }
                let d_ctx = digits[idx - order..idx].to_vec();
                let b_ctx = bs_seq[idx - order..idx].to_vec();
                digit_tables[order].entry(d_ctx).or_insert([0.0; 10])[d] += w;
                bs_tables[order].entry(b_ctx).or_insert([0.0; 2])[b] += w;
            }
        }

        let d_tot: f64 = digit_marg.iter().sum();
        let d_denom = (d_tot + 10.0 * params.alpha).max(1e-12);
        let mut digit_marg_p = [0.0f64; 10];
        for i in 0..10 {
            digit_marg_p[i] = (digit_marg[i] + params.alpha) / d_denom;
        }
        let b_tot: f64 = bs_marg.iter().sum();
        let b_denom = (b_tot + 2.0 * params.alpha).max(1e-12);
        let bs_marg_p = [
            (bs_marg[0] + params.alpha) / b_denom,
            (bs_marg[1] + params.alpha) / b_denom,
        ];

        (digit_tables, bs_tables, digit_marg_p, bs_marg_p)
    }

    fn predict_single_from_tables(
        tail_digits: &[u8],
        params: MarkovHyperParams,
        digit_tables: &DigitTables,
        bs_tables: &BsTables,
        digit_marg: &[f64; 10],
        bs_marg: &[f64; 2],
    ) -> ([f64; 10], f64, usize, f64, BTreeMap<usize, f64>) {
        let k = params.max_order.min(tail_digits.len());
        let mut d_accum = [0.0f64; 10];
        for i in 0..10 {
            d_accum[i] = digit_marg[i].clamp(1e-8, 1.0).ln();
        }
        let mut b_accum = [
            bs_marg[0].clamp(1e-8, 1.0).ln(),
            bs_marg[1].clamp(1e-8, 1.0).ln(),
        ];

        let mut order_weights_sum_d = 1.0;
        let mut order_weights_sum_b = 1.0;
        let bs_tail: Vec<u8> = tail_digits.iter().map(|&v| u8::from(v >= 5)).collect();
        let mut effective_order = 0usize;
        let mut matched_n_obs = 0.0f64;
        let mut order_breakdown = BTreeMap::new();

        for order in 1..=k {
            let d_ctx = &tail_digits[tail_digits.len() - order..];
            let b_ctx = &bs_tail[bs_tail.len() - order..];

            if let Some(d_counts) = digit_tables.get(order).and_then(|m| m.get(d_ctx)) {
                let n_d: f64 = d_counts.iter().sum();
                if n_d > 0.0 {
                    let eff_w = (order as f64).powf(params.order_power)
                        * (n_d / (n_d + 8.0 * params.alpha));
                    let denom = n_d + 10.0 * params.alpha;
                    for i in 0..10 {
                        let p_k = (d_counts[i] + params.alpha * digit_marg[i] * 10.0) / denom;
                        d_accum[i] += eff_w * p_k.clamp(1e-8, 1.0).ln();
                    }
                    order_weights_sum_d += eff_w;
                    effective_order = effective_order.max(order);
                    matched_n_obs = matched_n_obs.max(n_d);
                    order_breakdown.insert(order, (n_d * 100.0).round() / 100.0);
                }
            }

            if let Some(b_counts) = bs_tables.get(order).and_then(|m| m.get(b_ctx)) {
                let n_b: f64 = b_counts.iter().sum();
                if n_b > 0.0 {
                    let eff_wb = (order as f64).powf(params.order_power)
                        * (n_b / (n_b + 6.0 * params.alpha));
                    let denom = n_b + 2.0 * params.alpha;
                    for i in 0..2 {
                        let p_bk = (b_counts[i] + params.alpha * bs_marg[i] * 2.0) / denom;
                        b_accum[i] += eff_wb * p_bk.clamp(1e-8, 1.0).ln();
                    }
                    order_weights_sum_b += eff_wb;
                    matched_n_obs = matched_n_obs.max(n_b);
                }
            }
        }

        let mut d_logits = [0.0f64; 10];
        let denom_d = order_weights_sum_d.max(1e-9);
        for i in 0..10 {
            d_logits[i] = d_accum[i] / denom_d;
        }
        let denom_b = order_weights_sum_b.max(1e-9);
        let b_logits = [b_accum[0] / denom_b, b_accum[1] / denom_b];

        let mut digit_probs = softmax_10(&d_logits, params.temperature);
        let bs_probs = softmax_2(&b_logits, params.temperature);

        let digit_bs_big: f64 = digit_probs[5..10].iter().sum();
        let p_big = (0.55 * bs_probs[1] + 0.45 * digit_bs_big).clamp(1e-4, 1.0 - 1e-4);

        let big_sum: f64 = digit_probs[5..10].iter().sum();
        let small_sum: f64 = digit_probs[0..5].iter().sum();
        if big_sum > 1e-9 && small_sum > 1e-9 {
            let big_scale = p_big / big_sum;
            let small_scale = (1.0 - p_big) / small_sum;
            for p in &mut digit_probs[5..10] {
                *p *= big_scale;
            }
            for p in &mut digit_probs[0..5] {
                *p *= small_scale;
            }
            let norm: f64 = digit_probs.iter().sum();
            if norm > 0.0 {
                for p in &mut digit_probs {
                    *p /= norm;
                }
            }
        }

        (
            digit_probs,
            p_big,
            effective_order,
            (matched_n_obs * 100.0).round() / 100.0,
            order_breakdown,
        )
    }

    pub fn fit_sequence(
        &mut self,
        digits: &[u8],
        contiguous_step: Option<&[bool]>,
        optimize_constants: Option<bool>,
    ) {
        let arr: Vec<u8> = digits.iter().copied().filter(|&d| d <= 9).collect();
        self.digit_history = arr.clone();

        let should_opt = optimize_constants.unwrap_or(self.calibrate_constants);
        let mut chosen = self.params;
        let mut best_score = f64::INFINITY;

        if should_opt && arr.len() >= 120 {
            let val_len = (arr.len() / 5).clamp(40, 240);
            let split = arr.len() - val_len;
            let train_sub = &arr[..split];
            let contig_sub = contiguous_step.filter(|c| c.len() == arr.len()).map(|c| &c[..split]);
            let cand_alphas = [0.6, 1.25, 3.0, 6.0];
            let cand_halflives: Vec<usize> = if arr.len() > 500 {
                vec![200, 600, 1800]
            } else {
                vec![self.params.decay_halflife]
            };
            let cand_temps = [0.85, 1.0, 1.35];

            for &alpha in &cand_alphas {
                for &hl in &cand_halflives {
                    let trial_base = MarkovHyperParams {
                        max_order: self.params.max_order,
                        alpha,
                        decay_halflife: hl,
                        temperature: 1.0,
                        order_power: self.params.order_power,
                    };
                    let (dt, bt, dm, bm) = Self::build_tables(train_sub, trial_base, contig_sub);
                    for &temp in &cand_temps {
                        let trial_p = MarkovHyperParams {
                            max_order: self.params.max_order,
                            alpha,
                            decay_halflife: hl,
                            temperature: temp,
                            order_power: self.params.order_power,
                        };
                        let mut nll = 0.0;
                        for idx in split..arr.len() {
                            let start = idx.saturating_sub(trial_p.max_order);
                            let (_, p_big, _, _, _) = Self::predict_single_from_tables(
                                &arr[start..idx],
                                trial_p,
                                &dt,
                                &bt,
                                &dm,
                                &bm,
                            );
                            let prob = if arr[idx] >= 5 { p_big } else { 1.0 - p_big };
                            nll -= prob.clamp(1e-6, 1.0 - 1e-6).ln();
                        }
                        let mean_nll = nll / val_len.max(1) as f64;
                        if mean_nll < best_score {
                            best_score = mean_nll;
                            chosen = trial_p;
                        }
                    }
                }
            }
        }

        self.params = chosen;
        let contig_all = contiguous_step.filter(|c| c.len() == arr.len());
        let (dt, bt, dm, bm) = Self::build_tables(&arr, self.params, contig_all);
        self.digit_tables = dt;
        self.bs_tables = bt;
        self.digit_marginal = dm;
        self.bs_marginal = bm;
        self.has_sequence_tables = !arr.is_empty();
    }

    pub fn predict_horizon(&self, history_digits: Option<&[u8]>, steps: usize) -> Vec<HorizonForecast> {
        let total_steps = steps.max(1);
        if !self.has_sequence_tables {
            return (1..=total_steps)
                .map(|h| HorizonForecast {
                    step: h,
                    digit_probs: [0.1; 10],
                    big_prob: 0.5,
                    small_prob: 0.5,
                    red_prob: 0.5,
                    green_prob: 0.5,
                    violet_prob: 0.2,
                    predicted_digit: 5,
                    predicted_size: "Big".into(),
                    predicted_color: "green".into(),
                    context_n_obs: 0.0,
                    effective_order: 0,
                    order_support: BTreeMap::new(),
                })
                .collect();
        }

        let src = history_digits.unwrap_or(&self.digit_history);
        let tail_keep = (self.params.max_order + 2).max(16);
        let tail = if src.len() > tail_keep {
            &src[src.len() - tail_keep..]
        } else {
            src
        };

        // 10x10 1st-order transition matrix
        let mut trans = [[0.0f64; 10]; 10];
        for (d_prev, row) in trans.iter_mut().enumerate() {
            let key = vec![d_prev as u8];
            if let Some(cnt) = self.digit_tables.get(1).and_then(|m| m.get(&key)) {
                let s: f64 = cnt.iter().sum();
                if s > 0.0 {
                    let denom = s + 10.0 * self.params.alpha;
                    for j in 0..10 {
                        row[j] = (cnt[j] + self.params.alpha * self.digit_marginal[j] * 10.0) / denom;
                    }
                    continue;
                }
            }
            *row = self.digit_marginal;
        }

        let (d_probs_1, p_big_1, eff_1, n_obs_1, support_1) = Self::predict_single_from_tables(
            tail,
            self.params,
            &self.digit_tables,
            &self.bs_tables,
            &self.digit_marginal,
            &self.bs_marginal,
        );

        let mut cur_d = d_probs_1;
        let mut out = Vec::with_capacity(total_steps);

        for h in 1..=total_steps {
            let (step_d, step_big, step_eff) = if h == 1 {
                (d_probs_1, p_big_1, eff_1)
            } else {
                let mut next_d = [0.0f64; 10];
                for j in 0..10 {
                    next_d[j] = (0..10).map(|i| cur_d[i] * trans[i][j]).sum();
                }
                cur_d = next_d;
                let damp = (0.15 * (h - 1) as f64).min(0.65);
                let mut damped = [0.0f64; 10];
                let mut dsum = 0.0;
                for j in 0..10 {
                    damped[j] = (1.0 - damp) * cur_d[j] + damp * self.digit_marginal[j];
                    dsum += damped[j];
                }
                let denom = dsum.max(1e-12);
                for v in &mut damped {
                    *v /= denom;
                }
                let sb: f64 = damped[5..10].iter().sum();
                (damped, sb, eff_1.saturating_sub(h - 1).max(1))
            };

            let (d_big, d_small, d_red, d_green, d_violet) = digit_probs_to_derived(&step_d);
            let mut best_digit = 0usize;
            for i in 1..10 {
                if step_d[i] > step_d[best_digit] {
                    best_digit = i;
                }
            }
            let best_size = if d_big >= d_small { "Big" } else { "Small" }.to_string();
            let base_col = if d_red >= d_green { "red" } else { "green" };
            let best_color = if d_violet >= d_red.max(d_green) * 0.85 {
                format!("{base_col}|violet")
            } else {
                base_col.to_string()
            };

            out.push(HorizonForecast {
                step: h,
                digit_probs: step_d,
                big_prob: step_big,
                small_prob: 1.0 - step_big,
                red_prob: d_red,
                green_prob: d_green,
                violet_prob: d_violet,
                predicted_digit: best_digit as u8,
                predicted_size: best_size,
                predicted_color: best_color,
                context_n_obs: n_obs_1,
                effective_order: step_eff,
                order_support: support_1.clone(),
            });
        }

        out
    }
}
