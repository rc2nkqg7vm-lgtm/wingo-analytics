use wingo_math::changepoint::{bocpd_scan, pelt_segmentation};
use wingo_math::complexity::{
    lz76_count, permutation_entropy_segments, sample_entropy_segments,
};
use wingo_math::omission::compute_omission_matrix;
use wingo_math::prng::{approximate_entropy, mt19937_temper, mt19937_untemper};
use wingo_math::randomness::{binomial_balance, chi_square_uniformity};
use wingo_math::sprt::wald_sprt_llr;
use wingo_math::topological::extract_topological_features;
use wingo_math::wavelet::morlet_cwt_global_power;

#[test]
fn topological_matches_python_golden() {
    let s = [
        1.0, 2.0, 3.0, 4.0, 5.0, 4.0, 3.0, 2.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 0.0,
        1.0, 2.0,
    ];
    let feat = extract_topological_features(&s, 3, 2);
    assert_eq!(feat.tda_betti_0_count, 15.0);
    assert_eq!(feat.tda_betti_1_count, 105.0);
    assert!((feat.tda_max_lifespan - 4.898979485566356).abs() < 1e-9);
    assert!((feat.tda_mean_lifespan - 2.3665079393822155).abs() < 1e-9);
    assert!((feat.tda_persistent_entropy - 0.9827293500238756).abs() < 1e-9);
    assert!((feat.tda_wasserstein_amplitude - 27.827209202505376).abs() < 1e-9);
}

#[test]
fn prng_mt19937_and_approximate_entropy_match_python() {
    let tempered = mt19937_temper(123456789);
    assert_eq!(tempered, 39661819);
    assert_eq!(mt19937_untemper(tempered), 123456789);

    let mut cyclic = Vec::with_capacity(1000);
    for _ in 0..250 {
        cyclic.extend_from_slice(&[1.0, 2.0, 1.0, 2.0]);
    }
    let apen = approximate_entropy(&cyclic, 2, 0.2);
    assert!((apen - 5.010015856621308e-07).abs() < 1e-8);
}

#[test]
fn complexity_lz76_sampen_and_permen_match_python() {
    let (c, traj) = lz76_count(b"010101101110001011");
    assert_eq!(c, 6);
    assert_eq!(traj, vec![1, 2, 3, 4, 5]);

    let mut osc = Vec::with_capacity(60);
    for _ in 0..15 {
        osc.extend_from_slice(&[1.0, 3.0, 2.0, 4.0]);
    }
    let r_tol = 0.5637269253057491;
    let se = sample_entropy_segments(&[&osc], 2, r_tol);
    assert_eq!(se.matching_m, 392);
    assert_eq!(se.matching_m_plus_1, 392);
    assert!(se.sample_entropy.unwrap().abs() < 1e-9);

    let pe = permutation_entropy_segments(&[&osc], 4, 1).expect("valid permen");
    assert_eq!(pe.num_permutations, 57);
    assert!((pe.permutation_entropy - 0.4361).abs() < 1e-3);
    assert!((pe.statistical_complexity - 0.3268).abs() < 1e-3);
    assert!((pe.disequilibrium - 0.7495).abs() < 1e-3);
}

#[test]
fn changepoint_omission_randomness_sprt_and_wavelet() {
    let mut step_bits = vec![0u8; 30];
    step_bits.extend(vec![1u8; 30]);
    let bocpd = bocpd_scan(&step_bits, 1.0 / 200.0, 1.0, 1.0);
    assert_eq!(bocpd.changepoint_probabilities.len(), 60);
    assert!((*bocpd.changepoint_probabilities.last().unwrap() - 0.0026).abs() < 1e-3);
    assert_eq!(*bocpd.map_run_lengths.iter().max().unwrap(), 32);

    let mut step_nums = vec![1.0; 30];
    step_nums.extend(vec![8.0; 30]);
    assert_eq!(pelt_segmentation(&step_nums, 2.0), vec![30]);

    let nums = [0u8, 5, 7, 2, 7];
    let breaks = [false, false, false, true, false];
    let om = compute_omission_matrix(&nums, &breaks);
    assert_eq!(om[0][0], 0);
    assert_eq!(om[1][0], 1);
    assert_eq!(om[2][0], 2);
    assert_eq!(om[3][0], 1); // reset on break, then incremented
    assert_eq!(om[3][2], 0);

    let (chi2, counts) = chi_square_uniformity(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]).unwrap();
    assert_eq!(counts, [1; 10]);
    assert!(chi2.abs() < 1e-12);
    assert_eq!(binomial_balance(&[0, 1, 2, 5, 6, 7]).unwrap().0, 3);

    let sprt = wald_sprt_llr(&step_bits, 0.5, 0.65, 0.01, 0.01).unwrap();
    assert!(!sprt.1.is_empty());

    let pwr = morlet_cwt_global_power(&step_nums, &[4.0, 8.0, 16.0], 6.0);
    assert_eq!(pwr.len(), 3);
    assert!(pwr.iter().all(|v| v.is_finite() && *v >= 0.0));
}
