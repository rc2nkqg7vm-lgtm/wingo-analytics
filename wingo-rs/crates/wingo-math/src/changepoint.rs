use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BocpdResult {
    pub changepoint_probabilities: Vec<f64>,
    pub map_run_lengths: Vec<i64>,
}

pub fn bocpd_scan(x: &[u8], hazard: f64, alpha0: f64, beta0: f64) -> BocpdResult {
    let n = x.len();
    if n == 0 {
        return BocpdResult {
            changepoint_probabilities: Vec::new(),
            map_run_lengths: Vec::new(),
        };
    }

    let mut r_dist = vec![1.0f64];
    let mut run_lengths = vec![0i64];
    let mut alphas = vec![alpha0];
    let mut betas = vec![beta0];

    let mut cp_probs = Vec::with_capacity(n);
    let mut map_rl = Vec::with_capacity(n);

    for &raw_val in x {
        let val = if raw_val != 0 { 1.0 } else { 0.0 };
        let prior_pred = if val > 0.5 {
            alpha0 / (alpha0 + beta0)
        } else {
            beta0 / (alpha0 + beta0)
        };
        let total_r: f64 = r_dist.iter().sum();

        let len = r_dist.len();
        let mut next_r = Vec::with_capacity(len + 1);
        let mut next_rl = Vec::with_capacity(len + 1);
        let mut next_a = Vec::with_capacity(len + 1);
        let mut next_b = Vec::with_capacity(len + 1);

        next_r.push(prior_pred * hazard * total_r);
        next_rl.push(0);
        next_a.push(alpha0 + val);
        next_b.push(beta0 + (1.0 - val));

        for i in 0..len {
            let tot = alphas[i] + betas[i];
            let g_pred = if val > 0.5 {
                alphas[i] / tot
            } else {
                betas[i] / tot
            };
            next_r.push(r_dist[i] * g_pred * (1.0 - hazard));
            next_rl.push(run_lengths[i] + 1);
            next_a.push(alphas[i] + val);
            next_b.push(betas[i] + (1.0 - val));
        }

        let sum_p: f64 = next_r.iter().sum();
        if sum_p > 0.0 {
            for p in &mut next_r {
                *p /= sum_p;
            }
        } else {
            next_r.fill(0.0);
            next_r[0] = 1.0;
        }

        // Prune < 1e-4 while always preserving index 0
        let mut kept_r = Vec::with_capacity(next_r.len());
        let mut kept_rl = Vec::with_capacity(next_r.len());
        let mut kept_a = Vec::with_capacity(next_r.len());
        let mut kept_b = Vec::with_capacity(next_r.len());
        for i in 0..next_r.len() {
            if i == 0 || next_r[i] >= 1e-4 {
                kept_r.push(next_r[i]);
                kept_rl.push(next_rl[i]);
                kept_a.push(next_a[i]);
                kept_b.push(next_b[i]);
            }
        }
        let k_sum: f64 = kept_r.iter().sum();
        if k_sum > 0.0 {
            for p in &mut kept_r {
                *p /= k_sum;
            }
        }

        let mut best_idx = 0usize;
        let mut best_prob = kept_r[0];
        for (idx, &p) in kept_r.iter().enumerate() {
            if p > best_prob {
                best_prob = p;
                best_idx = idx;
            }
        }
        cp_probs.push(kept_r[0]);
        map_rl.push(kept_rl[best_idx]);

        r_dist = kept_r;
        run_lengths = kept_rl;
        alphas = kept_a;
        betas = kept_b;
    }

    BocpdResult {
        changepoint_probabilities: cp_probs,
        map_run_lengths: map_rl,
    }
}

pub fn pelt_segmentation(x: &[f64], penalty_factor: f64) -> Vec<usize> {
    let n = x.len();
    if n < 10 {
        return Vec::new();
    }
    let mean = x.iter().sum::<f64>() / (n as f64);
    let sigma2 = if n > 1 {
        x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / ((n - 1) as f64)
    } else {
        1.0
    }
    .max(1e-6);
    let beta = penalty_factor * sigma2 * (n.max(2) as f64).ln();

    let mut prefix = Vec::with_capacity(n + 1);
    let mut prefix_sq = Vec::with_capacity(n + 1);
    prefix.push(0.0);
    prefix_sq.push(0.0);
    let mut acc = 0.0;
    let mut acc_sq = 0.0;
    for &v in x {
        acc += v;
        acc_sq += v * v;
        prefix.push(acc);
        prefix_sq.push(acc_sq);
    }

    let min_size = 5usize;
    let mut f_cost = vec![f64::INFINITY; n + 1];
    f_cost[0] = -beta;
    let mut admissible = vec![0usize];
    let mut tau_prev = vec![0usize; n + 1];
    let mut next_admissible = Vec::with_capacity(n + 1);

    for t in min_size..=n {
        if t >= 2 * min_size {
            admissible.push(t - min_size);
        }
        let mut best_cost = f64::INFINITY;
        let mut best_s = 0usize;
        for &s in &admissible {
            let count = (t - s) as f64;
            let sm = prefix[t] - prefix[s];
            let sm_sq = prefix_sq[t] - prefix_sq[s];
            let seg_cost = (sm_sq - (sm * sm) / count).max(0.0);
            let tot = f_cost[s] + seg_cost + beta;
            if tot < best_cost {
                best_cost = tot;
                best_s = s;
            }
        }
        f_cost[t] = best_cost;
        tau_prev[t] = best_s;

        next_admissible.clear();
        for &s in &admissible {
            let count = (t - s) as f64;
            let sm = prefix[t] - prefix[s];
            let sm_sq = prefix_sq[t] - prefix_sq[s];
            let seg_cost = (sm_sq - (sm * sm) / count).max(0.0);
            if f_cost[s] + seg_cost <= best_cost + 1e-12 {
                next_admissible.push(s);
            }
        }
        std::mem::swap(&mut admissible, &mut next_admissible);
    }

    let mut cps = Vec::new();
    let mut curr = n;
    while curr > 0 {
        let prev = tau_prev[curr];
        if prev > 0 {
            cps.push(prev);
        }
        curr = prev;
    }
    cps.reverse();
    cps
}
