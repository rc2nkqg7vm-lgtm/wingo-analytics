# Statistical Methodology & Retrospective Research Safeguards

## Analytics & Probability Modules
- `analytics/probability.py` — `wilson_interval`, `entropy`, `entropy_analysis`, `bayesian_posterior_mean`.
- `analytics/randomness.py` — `_validate_df`, `chi_square_uniformity`, `binomial_balance`, `serial_correlation_test`, `poker_test`, `gap_test`, `spectral_dft_test`, `approximate_entropy_test` (with strict digit `0..9` range and finite checks).
- `analytics/sequences.py` — `transition_matrix`, `runs_test`, `runs_test_numbers`, `autocorrelation`, `_max_run_in_sequence`, `longest_streaks`, `contiguity_transition_analysis`, `bitwise_and_xor_diagnostics`.
- `analytics/omission.py` — Contiguity-aware digit omission intervals and censoring-unbiased waiting-time estimators.
- `analytics/advanced_fdr.py` & `analytics/significance.py` — Holm-Bonferroni, Benjamini-Hochberg, Storey positive FDR $q$-values, and permutation tests.
- `analytics/changepoint.py` & `analytics/sprt.py` — Beta-Bernoulli Bayesian Online Changepoint Detection (BOCPD), PELT BIC segmentation, and Wald mixture SPRT.
- `analytics/complexity.py` — Lempel-Ziv (`LZ76`), Sample Entropy (`SampEn`), Multiscale Entropy (`MSE`), and Bandt-Pompe Permutation Entropy.
- `analytics/wavelet.py` & `analytics/wavelet_spectral.py` — Dyadic wavelet energy decomposition and Welch spectral entropy.
- `analytics/topological.py` — Takens delay embedding ($d=3, \tau=2$) + Vietoris-Rips persistent homology (`beta_0`, `beta_1`, persistence entropy).
- `analytics/prng_cipher.py` & `analytics/ppm_suffix_tree.py` — NIST randomness suite (`EntropyAuditor` vectorized ApEn), MT19937/LCG diagnostics, and variable-order PPM suffix tree (`max_order=5`).
- `analytics/research_audit.py` — `MODEL_METADATA_REGISTRY` covering all `24` `MODEL_CATALOG` families, `N_eff` independence correction, ECE/Brier/LogLoss calibration metrics, temperature/Platt/isotonic scaling, split conformal sets, validation gates, and leakage detection.
- `analytics/predictive_benchmark.py` — `walk_forward_backtest` empirical $n$-gram evaluation.

## Core Safeguards
1. **Strict Contiguity Segmentation:** Streak, omission, transition, and rolling spectral metrics reset across missing period boundaries and `channel_id` transitions (`core/temporal.py` `annotate_contiguity`).
2. **Chronological Purge Discipline:** Out-of-sample evaluation and probability calibration enforce sequential `train | purge_gap | calibration | eval` non-overlap.
3. **Null Baseline Disclosure:** Reports consistently juxtapose empirical hit rates against coin-flip (`50%` Size) and uniform (`10%` Digit) baselines alongside Wilson confidence bounds and `N_eff`.
