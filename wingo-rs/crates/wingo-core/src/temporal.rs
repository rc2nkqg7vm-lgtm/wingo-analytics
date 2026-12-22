use chrono::{Duration, NaiveDate};
use regex::Regex;
use std::sync::OnceLock;

use crate::types::CanonicalRecord;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct YaarWinPeriod {
    pub draw_date: NaiveDate,
    pub series_code: String,
    pub draw_index: u32,
    pub daily_max_draws: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContiguityResult {
    pub segment_ids: Vec<i64>,
    pub is_contiguous_prev: Vec<bool>,
    pub missing_periods_count: usize,
    pub sequence_gaps_count: usize,
    pub boundary_breaks_count: usize,
}

pub fn daily_max_draws(series_code: &str) -> Option<u32> {
    match series_code {
        "10005" => Some(2880),
        "10001" => Some(1440),
        "10002" => Some(480),
        "10003" => Some(288),
        _ => None,
    }
}

pub fn parse_yaarwin_period(period: &str) -> Option<YaarWinPeriod> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"^([0-9]{8})(1000[1235])([0-9]{4})$").expect("valid regex"));
    let trimmed = period.trim();
    let caps = re.captures(trimmed)?;
    let date_part = caps.get(1)?.as_str();
    let series_code = caps.get(2)?.as_str();
    let seq_part = caps.get(3)?.as_str();

    let year: i32 = date_part[0..4].parse().ok()?;
    let month: u32 = date_part[4..6].parse().ok()?;
    let day: u32 = date_part[6..8].parse().ok()?;
    if !(2000..=2099).contains(&year) {
        return None;
    }
    let draw_date = NaiveDate::from_ymd_opt(year, month, day)?;
    let daily_max = daily_max_draws(series_code)?;
    let draw_index: u32 = seq_part.parse().ok()?;
    if draw_index == 0 || draw_index > daily_max {
        return None;
    }

    Some(YaarWinPeriod {
        draw_date,
        series_code: series_code.to_string(),
        draw_index,
        daily_max_draws: daily_max,
    })
}

pub fn advance_yaarwin_period(period: &str, steps: i64) -> Option<String> {
    let parsed = parse_yaarwin_period(period)?;
    let max_draws = parsed.daily_max_draws as i64;
    let zero_based = (parsed.draw_index as i64 - 1) + steps;
    let day_delta = zero_based.div_euclid(max_draws);
    let new_zero = zero_based.rem_euclid(max_draws);
    let new_date = parsed.draw_date.checked_add_signed(Duration::days(day_delta))?;
    Some(format!(
        "{}{}{:04}",
        new_date.format("%Y%m%d"),
        parsed.series_code,
        new_zero + 1
    ))
}

pub fn yaarwin_period_distance(prev: &str, curr: &str) -> Option<i64> {
    let p1 = parse_yaarwin_period(prev)?;
    let p2 = parse_yaarwin_period(curr)?;
    if p1.series_code != p2.series_code {
        return None;
    }
    let days_diff = (p2.draw_date - p1.draw_date).num_days();
    Some(days_diff * (p1.daily_max_draws as i64) + (p2.draw_index as i64 - p1.draw_index as i64))
}

pub fn parse_period_id(period: &str) -> (String, Option<String>, Option<i64>) {
    static PREFIXED_RE: OnceLock<Regex> = OnceLock::new();
    let re = PREFIXED_RE.get_or_init(|| Regex::new(r"^(.*-)([0-9]+)$").expect("valid regex"));
    let text = period.trim();
    if text.is_empty() {
        return (String::new(), None, None);
    }

    let (base_prefix, digits) = if text.bytes().all(|b| b.is_ascii_digit()) {
        (String::new(), text.to_string())
    } else if let Some(caps) = re.captures(text) {
        (
            caps.get(1).map(|m| m.as_str()).unwrap_or("").to_string(),
            caps.get(2).map(|m| m.as_str()).unwrap_or("").to_string(),
        )
    } else {
        return (text.to_string(), None, None);
    };

    if digits.len() >= 10
        && let (Ok(y), Ok(m), Ok(d), Ok(counter)) = (
            digits[0..4].parse::<i32>(),
            digits[4..6].parse::<u32>(),
            digits[6..8].parse::<u32>(),
            digits[8..].parse::<i64>(),
        )
        && (2000..=2099).contains(&y)
        && NaiveDate::from_ymd_opt(y, m, d).is_some()
    {
        return (base_prefix, Some(digits[0..8].to_string()), Some(counter));
    }

    let num = digits.parse::<i64>().ok();
    (base_prefix, None, num)
}

pub fn sort_key_for_period(period: &str) -> (u8, String, String, i64, String) {
    let (base_prefix, date_str, num) = parse_period_id(period);
    if let Some(n) = num {
        (0, base_prefix, date_str.unwrap_or_default(), n, period.to_string())
    } else {
        (1, period.to_string(), String::new(), 0, String::new())
    }
}

pub fn annotate_contiguity(records: &[CanonicalRecord]) -> ContiguityResult {
    let n = records.len();
    if n == 0 {
        return ContiguityResult {
            segment_ids: Vec::new(),
            is_contiguous_prev: Vec::new(),
            missing_periods_count: 0,
            sequence_gaps_count: 0,
            boundary_breaks_count: 0,
        };
    }

    let mut seg_ids = vec![1i64; n];
    let mut is_contig_prev = vec![false; n];
    let mut missing_periods_count = 0usize;
    let mut sequence_gaps_count = 0usize;
    let mut boundary_breaks_count = 0usize;

    for i in 1..n {
        let prev = &records[i - 1];
        let curr = &records[i];
        let mut contiguous = false;

        if prev.channel_id != curr.channel_id {
            boundary_breaks_count += 1;
        } else if let Some(yw_dist) = yaarwin_period_distance(&prev.period, &curr.period) {
            if yw_dist == 1 {
                contiguous = true;
            } else if yw_dist > 1 && yw_dist <= 10_000 {
                missing_periods_count += (yw_dist - 1) as usize;
                sequence_gaps_count += 1;
            } else {
                boundary_breaks_count += 1;
            }
        } else {
            let (p_pref, p_date, p_num) = parse_period_id(&prev.period);
            let (c_pref, c_date, c_num) = parse_period_id(&curr.period);
            if p_pref == c_pref
                && p_date == c_date
                && let (Some(pn), Some(cn)) = (p_num, c_num)
            {
                let diff = cn - pn;
                if diff == 1 {
                    contiguous = true;
                } else if diff > 1 && diff <= 10_000 {
                    missing_periods_count += (diff - 1) as usize;
                    sequence_gaps_count += 1;
                } else {
                    boundary_breaks_count += 1;
                }
            } else {
                boundary_breaks_count += 1;
            }
        }

        is_contig_prev[i] = contiguous;
        seg_ids[i] = if contiguous { seg_ids[i - 1] } else { seg_ids[i - 1] + 1 };
    }

    ContiguityResult {
        segment_ids: seg_ids,
        is_contiguous_prev: is_contig_prev,
        missing_periods_count,
        sequence_gaps_count,
        boundary_breaks_count,
    }
}
