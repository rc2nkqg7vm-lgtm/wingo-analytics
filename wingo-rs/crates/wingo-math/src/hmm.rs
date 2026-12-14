use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

const REGIME_NAMES: [&str; 3] = ["MOMENTUM", "ALTERNATION", "DIFFUSION"];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegimeDecodeResult {
    pub active_regime: String,
    pub confidence: f64,
    pub regime_probs: BTreeMap<String, f64>,
    pub p_repeat: f64,
    pub p_switch: f64,
    pub current_streak: usize,
    pub streak_bias: f64,
    pub viterbi_state: String,
}

#[derive(Debug, Clone)]
pub struct WinGoRegimeHMM {
    pub prior: [f64; 3],
    pub base_trans_mat: [[f64; 3]; 3],
    pub trans_mat: [[f64; 3]; 3],
    pub emission_mat: [[f64; 2]; 3],
}

impl Default for WinGoRegimeHMM {
    fn default() -> Self {
        Self::new()
    }
}

impl WinGoRegimeHMM {
    pub fn new() -> Self {
        let base_trans = [[0.72, 0.14, 0.14], [0.14, 0.72, 0.14], [0.20, 0.20, 0.60]];
        Self {
            prior: [0.35, 0.35, 0.30],
            base_trans_mat: base_trans,
            trans_mat: base_trans,
            // Col 0 = Switch (Y_t != Y_{t-1}), Col 1 = Repeat (Y_t == Y_{t-1})
            emission_mat: [[0.18, 0.82], [0.82, 0.18], [0.50, 0.50]],
        }
    }

    fn to_binary_sizes(values: &[u8]) -> Vec<u8> {
        let has_above_one = values.iter().any(|&v| v > 1);
        values
            .iter()
            .map(|&v| {
                if has_above_one {
                    u8::from(v >= 5)
                } else {
                    u8::from(v >= 1)
                }
            })
            .collect()
    }

    pub fn fit(&mut self, digits: &[u8]) {
        self.trans_mat = self.base_trans_mat;
        let arr = Self::to_binary_sizes(digits);
        if arr.len() >= 10 {
            let switches = arr.windows(2).filter(|w| w[0] != w[1]).count() as f64;
            let total = (arr.len() - 1) as f64;
            let repeats = total - switches;
            let p_rep = repeats / total.max(1.0);
            if p_rep > 0.60 {
                let p00 = (0.70 + 0.20 * (p_rep - 0.5)).min(0.85);
                let rem0 = (1.0 - p00) / 2.0;
                self.trans_mat[0] = [p00, rem0, rem0];
            } else if p_rep < 0.40 {
                let p11 = (0.70 + 0.20 * (0.5 - p_rep)).min(0.85);
                let rem1 = (1.0 - p11) / 2.0;
                self.trans_mat[1] = [rem1, p11, rem1];
            }
        }
    }

    pub fn predict_regime(&self, digits: &[u8]) -> String {
        self.decode_regime(digits).active_regime
    }

    pub fn decode_regime(&self, sizes_or_digits: &[u8]) -> RegimeDecodeResult {
        let arr = Self::to_binary_sizes(sizes_or_digits);
        let n = arr.len();
        if n < 3 {
            let mut probs = BTreeMap::new();
            probs.insert("MOMENTUM".into(), 0.333);
            probs.insert("ALTERNATION".into(), 0.333);
            probs.insert("DIFFUSION".into(), 0.334);
            return RegimeDecodeResult {
                active_regime: "DIFFUSION".into(),
                confidence: 0.50,
                regime_probs: probs,
                p_repeat: 0.50,
                p_switch: 0.50,
                current_streak: 1,
                streak_bias: 0.0,
                viterbi_state: "DIFFUSION".into(),
            };
        }

        let transitions: Vec<usize> = arr
            .windows(2)
            .map(|w| usize::from(w[0] == w[1]))
            .collect();
        let t_len = transitions.len();
        let mut alpha = vec![[0.0f64; 3]; t_len];

        let obs0 = transitions[0];
        let mut c0 = 0.0;
        for s in 0..3 {
            alpha[0][s] = self.prior[s] * self.emission_mat[s][obs0];
            c0 += alpha[0][s];
        }
        if c0 > 1e-12 {
            for a in &mut alpha[0] {
                *a /= c0;
            }
        } else {
            alpha[0] = [1.0 / 3.0; 3];
        }

        for t in 1..t_len {
            let obs_t = transitions[t];
            let mut ct = 0.0;
            for j in 0..3 {
                let pred: f64 = (0..3).map(|i| alpha[t - 1][i] * self.trans_mat[i][j]).sum();
                alpha[t][j] = pred * self.emission_mat[j][obs_t];
                ct += alpha[t][j];
            }
            if ct > 1e-12 {
                for a in &mut alpha[t] {
                    *a /= ct;
                }
            } else {
                alpha[t] = [1.0 / 3.0; 3];
            }
        }

        let final_probs = alpha[t_len - 1];
        let mut best_idx = 0usize;
        for s in 1..3 {
            if final_probs[s] > final_probs[best_idx] {
                best_idx = s;
            }
        }
        let active_regime = REGIME_NAMES[best_idx].to_string();
        let confidence = final_probs[best_idx];

        // Viterbi decoding
        let mut delta = vec![[0.0f64; 3]; t_len];
        let mut psi = vec![[0usize; 3]; t_len];
        for s in 0..3 {
            let v = (self.prior[s] * self.emission_mat[s][obs0]).clamp(1e-12, 1.0);
            delta[0][s] = v.ln();
        }
        for t in 1..t_len {
            let obs_t = transitions[t];
            for j in 0..3 {
                let mut best_prev = 0usize;
                let mut best_val = f64::NEG_INFINITY;
                for i in 0..3 {
                    let cand = delta[t - 1][i] + self.trans_mat[i][j].clamp(1e-12, 1.0).ln();
                    if cand > best_val {
                        best_val = cand;
                        best_prev = i;
                    }
                }
                psi[t][j] = best_prev;
                delta[t][j] = best_val + self.emission_mat[j][obs_t].max(1e-12).ln();
            }
        }

        let mut vit_last = 0usize;
        for s in 1..3 {
            if delta[t_len - 1][s] > delta[t_len - 1][vit_last] {
                vit_last = s;
            }
        }
        let vit_state = REGIME_NAMES[vit_last].to_string();

        // Tail streak
        let last_val = arr[n - 1];
        let mut cur_streak = 1usize;
        for &val in arr[..n - 1].iter().rev() {
            if val == last_val {
                cur_streak += 1;
            } else {
                break;
            }
        }

        let mut next_state_dist = [0.0f64; 3];
        for j in 0..3 {
            next_state_dist[j] = (0..3).map(|i| final_probs[i] * self.trans_mat[i][j]).sum();
        }
        let p_repeat: f64 = (0..3)
            .map(|j| next_state_dist[j] * self.emission_mat[j][1])
            .sum();
        let p_switch: f64 = (0..3)
            .map(|j| next_state_dist[j] * self.emission_mat[j][0])
            .sum();

        let streak_bias = if active_regime == "MOMENTUM" {
            (p_repeat - 0.50) * (0.4 + 0.15 * cur_streak as f64).min(1.0)
        } else if active_regime == "ALTERNATION" {
            (0.50 - p_switch) * 0.50
        } else {
            0.0
        };

        let round4 = |x: f64| (x * 10000.0).round() / 10000.0;
        let mut regime_probs = BTreeMap::new();
        regime_probs.insert("MOMENTUM".into(), round4(final_probs[0]));
        regime_probs.insert("ALTERNATION".into(), round4(final_probs[1]));
        regime_probs.insert("DIFFUSION".into(), round4(final_probs[2]));

        RegimeDecodeResult {
            active_regime,
            confidence: round4(confidence),
            regime_probs,
            p_repeat: round4(p_repeat),
            p_switch: round4(p_switch),
            current_streak: cur_streak,
            streak_bias: round4(streak_bias),
            viterbi_state: vit_state,
        }
    }
}
