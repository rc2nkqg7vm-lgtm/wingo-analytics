use std::collections::HashMap;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SampleEntropyResult {
    pub matching_m: usize,
    pub matching_m_plus_1: usize,
    pub sample_entropy: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PermEntropyResult {
    pub num_permutations: usize,
    pub permutation_entropy: f64,
    pub statistical_complexity: f64,
    pub disequilibrium: f64,
}

pub fn lz76_count(s: &[u8]) -> (usize, Vec<usize>) {
    let n = s.len();
    if n == 0 {
        return (0, Vec::new());
    }
    let contains = |haystack: &[u8], needle: &[u8]| -> bool {
        if needle.is_empty() {
            return true;
        }
        if haystack.len() < needle.len() {
            return false;
        }
        haystack.windows(needle.len()).any(|w| w == needle)
    };

    let mut pos = 1usize;
    let mut c = 1usize;
    let mut trajectory = vec![1usize];
    while pos < n {
        let max_len = n - pos;
        if !contains(&s[..pos], &s[pos..pos + 1]) {
            c += 1;
            pos += 1;
            trajectory.push(c);
            continue;
        }
        let mut lo = 1usize;
        let mut hi = 2usize;
        while hi <= max_len && contains(&s[..pos + hi - 1], &s[pos..pos + hi]) {
            lo = hi;
            hi *= 2;
        }
        let mut hi_clamped = hi.min(max_len);
        let mut best = lo;
        while lo <= hi_clamped {
            let mid = (lo + hi_clamped) / 2;
            if contains(&s[..pos + mid - 1], &s[pos..pos + mid]) {
                best = mid;
                lo = mid + 1;
            } else {
                hi_clamped = mid - 1;
            }
        }
        if pos + best >= n {
            c += 1;
            break;
        }
        c += 1;
        pos += best + 1;
        trajectory.push(c);
    }
    (c, trajectory)
}

pub fn sample_entropy_segments(
    segments: &[&[f64]],
    m: usize,
    r_tol: f64,
) -> SampleEntropyResult {
    let mut xm: Vec<&[f64]> = Vec::new();
    let mut xm1: Vec<&[f64]> = Vec::new();
    for seg in segments {
        let k = seg.len();
        if k <= m + 1 {
            continue;
        }
        for i in 0..(k - m) {
            xm.push(&seg[i..i + m]);
            xm1.push(&seg[i..i + m + 1]);
        }
    }
    let n_vec = xm.len();
    if n_vec < 2 {
        return SampleEntropyResult {
            matching_m: 0,
            matching_m_plus_1: 0,
            sample_entropy: None,
        };
    }

    let mut b_count = 0usize;
    let mut a_count = 0usize;
    for i in 0..n_vec {
        let ti = xm[i];
        let ti1 = xm1[i];
        for j in (i + 1)..n_vec {
            let tj = xm[j];
            let mut m_match = true;
            for col in 0..m {
                if (ti[col] - tj[col]).abs() > r_tol {
                    m_match = false;
                    break;
                }
            }
            if m_match {
                b_count += 1;
                if (ti1[m] - xm1[j][m]).abs() <= r_tol {
                    a_count += 1;
                }
            }
        }
    }

    let sample_entropy = if b_count > 0 && a_count > 0 {
        Some(-((a_count as f64) / (b_count as f64)).ln())
    } else {
        None
    };

    SampleEntropyResult {
        matching_m: b_count,
        matching_m_plus_1: a_count,
        sample_entropy,
    }
}

pub fn permutation_entropy_segments(
    segments: &[&[f64]],
    d: usize,
    tau: usize,
) -> Option<PermEntropyResult> {
    if d < 2 || tau < 1 {
        return None;
    }
    let span = (d - 1) * tau + 1;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut total_vectors = 0usize;

    let mut counts: HashMap<Vec<u8>, usize> = HashMap::new();
    for seg in segments {
        for &v in *seg {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
        if seg.len() < span {
            continue;
        }
        let n_win = seg.len() - span + 1;
        total_vectors += n_win;
        for start in 0..n_win {
            let mut pairs: Vec<(f64, u8)> = (0..d)
                .map(|k| (seg[start + k * tau], k as u8))
                .collect();
            pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let motif: Vec<u8> = pairs.into_iter().map(|(_, idx)| idx).collect();
            *counts.entry(motif).or_insert(0) += 1;
        }
    }

    if total_vectors < 20 {
        return None;
    }
    if (max_v - min_v).abs() <= 1e-12 {
        return Some(PermEntropyResult {
            num_permutations: total_vectors,
            permutation_entropy: 0.0,
            statistical_complexity: 0.0,
            disequilibrium: 1.0,
        });
    }

    let fact_d: f64 = (1..=d).map(|v| v as f64).product();
    let ln_fact = fact_d.ln();
    let probs: Vec<f64> = counts
        .values()
        .map(|&c| (c as f64) / (total_vectors as f64))
        .collect();

    let s_p: f64 = probs
        .iter()
        .filter(|&&p| p > 0.0)
        .map(|&p| -p * p.ln())
        .sum();
    let h_norm = if fact_d > 1.0 { s_p / ln_fact } else { 0.0 };

    let unif = 1.0 / fact_d;
    let zeros_cnt = (fact_d as usize).saturating_sub(probs.len());
    let mut s_mix: f64 = probs
        .iter()
        .map(|&p| {
            let m = 0.5 * (p + unif);
            if m > 0.0 { -m * m.ln() } else { 0.0 }
        })
        .sum();
    if zeros_cnt > 0 {
        let m_zero = 0.5 * unif;
        s_mix += (zeros_cnt as f64) * (-m_zero * m_zero.ln());
    }

    let d_js = (s_mix - 0.5 * s_p - 0.5 * ln_fact).max(0.0);
    let denom_q0 = ((fact_d + 1.0) / fact_d) * (fact_d + 1.0).ln()
        - 2.0 * (2.0 * fact_d).ln()
        + ln_fact;
    let q0 = if denom_q0.abs() > 1e-12 {
        -2.0 / denom_q0
    } else {
        1.0
    };
    let disequilibrium = (q0 * d_js).clamp(0.0, 1.0);
    let statistical_complexity = h_norm * disequilibrium;

    Some(PermEntropyResult {
        num_permutations: total_vectors,
        permutation_entropy: h_norm,
        statistical_complexity,
        disequilibrium,
    })
}
