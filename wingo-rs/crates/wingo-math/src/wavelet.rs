use std::f64::consts::PI;

use rustfft::{FftPlanner, num_complex::Complex};

pub fn morlet_cwt_global_power(series: &[f64], periods: &[f64], omega0: f64) -> Vec<f64> {
    let nb = series.len();
    if nb < 16 || periods.is_empty() {
        return vec![0.0; periods.len()];
    }

    let mean = series.iter().sum::<f64>() / (nb as f64);
    let var = series.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (nb as f64);
    if var <= 1e-12 {
        return vec![0.0; periods.len()];
    }
    let std = var.sqrt();

    let n_pad = nb.next_power_of_two().max(2);
    let mut buf: Vec<Complex<f64>> = vec![Complex::new(0.0, 0.0); n_pad];
    for i in 0..nb {
        buf[i] = Complex::new((series[i] - mean) / std, 0.0);
    }

    let mut planner = FftPlanner::<f64>::new();
    let fft_fwd = planner.plan_fft_forward(n_pad);
    let fft_inv = planner.plan_fft_inverse(n_pad);
    fft_fwd.process(&mut buf);

    let fourier_factor = (4.0 * PI) / (omega0 + (2.0 + omega0 * omega0).sqrt());
    let mut freqs = Vec::with_capacity(n_pad);
    for k in 0..n_pad {
        let f = if k <= n_pad / 2 {
            (k as f64) / (n_pad as f64)
        } else {
            ((k as isize) - (n_pad as isize)) as f64 / (n_pad as f64)
        };
        freqs.push(2.0 * PI * f);
    }

    let scale_inv = 1.0 / (n_pad as f64);
    let mut out = Vec::with_capacity(periods.len());
    for &p in periods {
        let s = p / fourier_factor;
        let norm_const = (2.0 * PI * s).sqrt() * PI.powf(-0.25);
        let mut work = vec![Complex::new(0.0, 0.0); n_pad];
        for k in 0..n_pad {
            if freqs[k] > 0.0 {
                let d_val = norm_const * (-0.5 * (s * freqs[k] - omega0).powi(2)).exp();
                work[k] = buf[k] * d_val;
            }
        }
        fft_inv.process(&mut work);
        let sum_pwr: f64 = work[..nb]
            .iter()
            .map(|c| {
                let scaled = Complex::new(c.re * scale_inv, c.im * scale_inv);
                scaled.norm_sqr()
            })
            .sum();
        out.push(sum_pwr / (nb as f64));
    }
    out
}
