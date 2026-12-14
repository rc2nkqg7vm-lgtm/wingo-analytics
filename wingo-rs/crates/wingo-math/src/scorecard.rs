use serde::{Deserialize, Serialize};
use wingo_core::temporal::sort_key_for_period;
use wingo_core::types::{CanonicalRecord, DrawColor, DrawSize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditItem {
    pub period: String,
    pub actual_number: u8,
    pub actual_size: String,
    pub predicted_size: String,
    pub predicted_color: String,
    pub predicted_digit: u8,
    pub top3_digits: Vec<u8>,
    pub is_sniper_call: bool,
    pub is_standby: bool,
    pub size_hit: bool,
    pub color_hit: bool,
    pub top3_hit: bool,
    pub digit_hit: bool,
    pub unit_pnl: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScorecardSummary {
    pub total_audited: usize,
    pub size_accuracy_pct: f64,
    pub color_accuracy_pct: f64,
    pub top3_accuracy_pct: f64,
    pub digit_accuracy_pct: f64,
    pub sniper_accuracy_pct: f64,
    pub sniper_total_calls: usize,
    pub rolling_10_accuracy: f64,
    pub unit_profit_factor: f64,
    pub current_streak: i64,
    pub longest_win_streak: usize,
}

fn color_matches(pred: &str, actual: &str) -> bool {
    let p_low = pred.to_ascii_lowercase();
    let a_low = actual.to_ascii_lowercase();
    for tok in p_low.split(['|', '+', ',']) {
        let t = tok.trim();
        if !t.is_empty() && a_low.split(['|', '+', ',']).any(|at| at.trim() == t) {
            return true;
        }
    }
    false
}

fn is_excluded_period(period: &str) -> bool {
    let p = period.trim();
    p.is_empty()
        || p.starts_with("SYNTH")
        || p.starts_with("SIM")
        || p.starts_with("TEST")
        || p.contains("10006")
}

pub fn audit_records(records: &[CanonicalRecord]) -> ScorecardSummary {
    let mut ordered: Vec<&CanonicalRecord> = records
        .iter()
        .filter(|r| r.number <= 9 && !is_excluded_period(&r.period))
        .collect();
    ordered.sort_by_key(|r| sort_key_for_period(&r.period));

    if ordered.len() < 20 {
        return ScorecardSummary {
            total_audited: 0,
            size_accuracy_pct: 50.0,
            color_accuracy_pct: 40.0,
            top3_accuracy_pct: 30.0,
            digit_accuracy_pct: 10.0,
            sniper_accuracy_pct: 0.0,
            sniper_total_calls: 0,
            rolling_10_accuracy: 50.0,
            unit_profit_factor: 0.0,
            current_streak: 0,
            longest_win_streak: 0,
        };
    }

    let nums: Vec<u8> = ordered.iter().map(|r| r.number).collect();
    let mut items = Vec::new();

    for i in 15..nums.len() {
        let start = i.saturating_sub(30);
        let recent = &nums[start..i];
        let act_num = nums[i];
        let act_size = DrawSize::from_digit(act_num).as_str();
        let act_color = DrawColor::from_digit(act_num).as_str();

        let bs_slice: Vec<u8> = recent.iter().map(|&d| u8::from(d >= 5)).collect();
        let mut streak = 1usize;
        let last_b = bs_slice[bs_slice.len() - 1];
        for &b in bs_slice[..bs_slice.len() - 1].iter().rev() {
            if b == last_b {
                streak += 1;
            } else {
                break;
            }
        }
        let blen = bs_slice.len();
        let is_pp = blen >= 4
            && bs_slice[blen - 1] != bs_slice[blen - 2]
            && bs_slice[blen - 2] != bs_slice[blen - 3];

        let mut counts = [0usize; 10];
        for &d in recent {
            counts[d as usize] += 1;
        }
        let mut order: Vec<u8> = (0..10).collect();
        order.sort_by(|&a, &b| counts[b as usize].cmp(&counts[a as usize]).then(a.cmp(&b)));
        let top3 = order[..3].to_vec();
        let top_digit = top3[0];

        let mean_bs = bs_slice.iter().map(|&b| b as f64).sum::<f64>() / bs_slice.len() as f64;
        let (pred_size, is_sniper) = if streak >= 3 {
            (if last_b == 1 { "Big" } else { "Small" }, true)
        } else if is_pp {
            (if last_b == 1 { "Small" } else { "Big" }, true)
        } else if (mean_bs - 0.5).abs() >= 0.15 {
            (if mean_bs >= 0.5 { "Big" } else { "Small" }, true)
        } else {
            (if mean_bs >= 0.5 { "Big" } else { "Small" }, false)
        };

        let s_hit = pred_size.eq_ignore_ascii_case(act_size);
        let red_cnt = recent.iter().filter(|&&d| d % 2 == 0).count();
        let green_cnt = recent.len() - red_cnt;
        let pred_color = if red_cnt >= green_cnt { "Red" } else { "Green" };
        let c_hit = color_matches(pred_color, act_color);

        let is_standby = !is_sniper;
        let unit_pnl: f64 = if is_standby {
            0.0
        } else if s_hit {
            0.96
        } else {
            -1.0
        };

        items.push(AuditItem {
            period: ordered[i].period.clone(),
            actual_number: act_num,
            actual_size: act_size.into(),
            predicted_size: pred_size.into(),
            predicted_color: pred_color.into(),
            predicted_digit: top_digit,
            top3_hit: top3.contains(&act_num),
            top3_digits: top3,
            is_sniper_call: is_sniper,
            is_standby,
            size_hit: s_hit,
            color_hit: c_hit,
            digit_hit: act_num == top_digit,
            unit_pnl: (unit_pnl * 100.0).round() / 100.0,
        });
    }

    let n_tot = items.len();
    let size_hits = items.iter().filter(|x| x.size_hit).count();
    let color_hits = items.iter().filter(|x| x.color_hit).count();
    let top3_hits = items.iter().filter(|x| x.top3_hit).count();
    let digit_hits = items.iter().filter(|x| x.digit_hit).count();
    let total_pnl: f64 = items.iter().map(|x| x.unit_pnl).sum();

    let r10_start = n_tot.saturating_sub(10);
    let r10_slice = &items[r10_start..];
    let r10_acc =
        (r10_slice.iter().filter(|x| x.size_hit).count() as f64 / r10_slice.len().max(1) as f64)
            * 100.0;

    let sniper_calls: Vec<&AuditItem> = items.iter().filter(|x| x.is_sniper_call).collect();
    let sniper_hits = sniper_calls.iter().filter(|x| x.size_hit).count();
    let sniper_acc = if sniper_calls.is_empty() {
        0.0
    } else {
        (sniper_hits as f64 / sniper_calls.len() as f64) * 100.0
    };

    let mut cur_streak = 0i64;
    let mut max_win_streak = 0usize;
    let mut running_win_streak = 0usize;
    for it in &items {
        if it.size_hit {
            cur_streak = if cur_streak > 0 { cur_streak + 1 } else { 1 };
            running_win_streak += 1;
            if running_win_streak > max_win_streak {
                max_win_streak = running_win_streak;
            }
        } else {
            cur_streak = if cur_streak < 0 { cur_streak - 1 } else { -1 };
            running_win_streak = 0;
        }
    }

    let round1 = |v: f64| (v * 10.0).round() / 10.0;
    ScorecardSummary {
        total_audited: n_tot,
        size_accuracy_pct: round1((size_hits as f64 / n_tot as f64) * 100.0),
        color_accuracy_pct: round1((color_hits as f64 / n_tot as f64) * 100.0),
        top3_accuracy_pct: round1((top3_hits as f64 / n_tot as f64) * 100.0),
        digit_accuracy_pct: round1((digit_hits as f64 / n_tot as f64) * 100.0),
        sniper_accuracy_pct: round1(sniper_acc),
        sniper_total_calls: sniper_calls.len(),
        rolling_10_accuracy: round1(r10_acc),
        unit_profit_factor: (total_pnl * 100.0).round() / 100.0,
        current_streak: cur_streak,
        longest_win_streak: max_win_streak,
    }
}
