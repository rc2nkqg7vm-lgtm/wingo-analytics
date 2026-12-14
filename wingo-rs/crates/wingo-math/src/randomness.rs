pub fn chi_square_uniformity(numbers: &[u8]) -> Option<(f64, [u64; 10])> {
    if numbers.is_empty() {
        return None;
    }
    let mut counts = [0u64; 10];
    let mut valid = 0u64;
    for &d in numbers {
        if d <= 9 {
            counts[d as usize] += 1;
            valid += 1;
        }
    }
    if valid == 0 {
        return None;
    }
    let expected = (valid as f64) / 10.0;
    let chi2: f64 = counts
        .iter()
        .map(|&c| {
            let diff = (c as f64) - expected;
            (diff * diff) / expected
        })
        .sum();
    Some((chi2, counts))
}

pub fn binomial_balance(numbers: &[u8]) -> Option<(u64, u64, f64)> {
    let mut big = 0u64;
    let mut small = 0u64;
    for &d in numbers {
        if d <= 9 {
            if d >= 5 {
                big += 1;
            } else {
                small += 1;
            }
        }
    }
    let total = big + small;
    if total == 0 {
        return None;
    }
    Some((big, small, (big as f64) / (total as f64)))
}
