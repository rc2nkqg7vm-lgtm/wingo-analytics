use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HedgeInput {
    pub predicted_size: String,
    pub predicted_size_prob: f64,
    pub predicted_color: String,
    pub predicted_color_prob: f64,
    pub top3_digits: Vec<(u8, f64)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DualLegHedge {
    pub status: String,
    pub primary_stake_inr: f64,
    pub primary_gross_inr: f64,
    pub primary_net_profit_inr: f64,
    pub color_enabled: bool,
    pub color_stake_inr: f64,
    pub color_payout_multiplier: f64,
    pub color_gross_inr: f64,
    pub color_net_profit_inr: f64,
    pub digit_enabled: bool,
    pub digit_unit_stake_inr: f64,
    pub digit_total_stake_inr: f64,
    pub digit_gross_per_hit_inr: f64,
    pub total_hedged_outlay_inr: f64,
    pub full_strike_net_inr: f64,
    pub size_win_color_miss_net_inr: f64,
    pub color_protected_net_inr: f64,
    pub digit_captured_net_inr: f64,
    pub complete_miss_drawdown_inr: f64,
}

#[inline]
fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

pub fn compute_dual_leg_hedge(
    input: &HedgeInput,
    base_stake: float_type_alias_fix::F64,
    enable_color_hedge: bool,
    enable_digit_hedge: bool,
) -> DualLegHedge {
    let stake = base_stake.max(10.0);
    let is_pure_violet = input.predicted_color.trim().eq_ignore_ascii_case("violet");
    let top3_mass: f64 = input.top3_digits.iter().map(|(_, p)| *p).sum();

    let primary_stake = round2(stake);
    let primary_payout_mult = 1.96;
    let primary_gross = round2(primary_stake * primary_payout_mult);
    let primary_net_win = round2(primary_gross - primary_stake);

    let color_payout_mult = if is_pure_violet { 4.50 } else { 1.96 };
    let mut color_stake = 0.0;
    let mut color_gross = 0.0;
    let mut color_net = 0.0;
    if enable_color_hedge && input.predicted_color_prob >= 0.35 {
        let target_recovery = primary_stake * 0.50;
        color_stake = round2((target_recovery / (color_payout_mult - 1.0)).max(10.0));
        color_gross = round2(color_stake * color_payout_mult);
        color_net = round2(color_gross - color_stake);
    }

    let digit_payout_mult = 9.80;
    let mut digit_unit_stake = 0.0;
    let mut digit_total_stake = 0.0;
    let mut digit_gross_per_hit = 0.0;
    if enable_digit_hedge && !input.top3_digits.is_empty() && top3_mass >= 0.28 {
        digit_unit_stake = round2((primary_stake * 0.05).max(5.0));
        digit_total_stake = round2(digit_unit_stake * input.top3_digits.len() as f64);
        digit_gross_per_hit = round2(digit_unit_stake * digit_payout_mult);
    }

    let total_hedged_outlay = round2(primary_stake + color_stake + digit_total_stake);
    let scen_a_net = round2(primary_gross + color_gross - total_hedged_outlay);
    let scen_b_net = round2(primary_gross - total_hedged_outlay);
    let scen_c_net = round2(color_gross - total_hedged_outlay);
    let scen_d_net = round2(digit_gross_per_hit - total_hedged_outlay);
    let scen_e_net = round2(-total_hedged_outlay);

    DualLegHedge {
        status: "ready".into(),
        primary_stake_inr: primary_stake,
        primary_gross_inr: primary_gross,
        primary_net_profit_inr: primary_net_win,
        color_enabled: color_stake > 0.0,
        color_stake_inr: color_stake,
        color_payout_multiplier: color_payout_mult,
        color_gross_inr: color_gross,
        color_net_profit_inr: color_net,
        digit_enabled: digit_total_stake > 0.0,
        digit_unit_stake_inr: digit_unit_stake,
        digit_total_stake_inr: digit_total_stake,
        digit_gross_per_hit_inr: digit_gross_per_hit,
        total_hedged_outlay_inr: total_hedged_outlay,
        full_strike_net_inr: scen_a_net,
        size_win_color_miss_net_inr: scen_b_net,
        color_protected_net_inr: scen_c_net,
        digit_captured_net_inr: scen_d_net,
        complete_miss_drawdown_inr: scen_e_net,
    }
}

mod float_type_alias_fix {
    pub type F64 = f64;
}
