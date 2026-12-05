# Statistical Methodology & Retrospective Research Safeguards

## Analytics & Probability Modules
### `analytics/probability.py` (102 lines)
- Top-level functions: `wilson_interval` (L17), `entropy` (L38), `entropy_analysis` (L50), `bayesian_posterior_mean` (L92)
### `analytics/randomness.py` (530 lines)
- Top-level functions: `_validate_df` (L26), `chi_square_uniformity` (L39), `binomial_balance` (L95), `serial_correlation_test` (L130), `poker_test` (L206), `gap_test` (L293), `spectral_dft_test` (L385), `approximate_entropy_test` (L454)
### `analytics/sequences.py` (308 lines)
- Top-level functions: `transition_matrix` (L17), `runs_test` (L22), `runs_test_numbers` (L27), `autocorrelation` (L86), `_max_run_in_sequence` (L131), `longest_streaks` (L150), `contiguity_transition_analysis` (L200), `bitwise_and_xor_diagnostics` (L252)
### `analytics/research_audit.py` (353 lines)
- Top-level functions: `get_model_metadata` (L55), `_bootstrap_ci` (L64), `compute_expected_calibration_error` (L75), `compute_extended_binary_metrics` (L101), `apply_model_temperature` (L151), `fit_oof_model_temperatures` (L160), `fit_and_apply_calibration` (L180), `compute_conformal_prediction_sets` (L219), `compute_model_independence_analysis` (L253), `evaluate_model_validation_gate` (L290), `detect_confidence_anomalies_and_leakage` (L309)
### `analytics/predictive_benchmark.py` (160 lines)
- Top-level functions: `_validate_df` (L20), `_empirical_ngram_step` (L24), `walk_forward_backtest` (L83)

## Core Statistical Methods
1. **Marginal & Binomial Balance:** `chi_square_uniformity` over digits `0..9` and `binomial_balance` over Big (`5..9`) vs Small (`0..4`).
2. **Uncertainty Quantification:** Exact Wilson score intervals (`wilson_interval`) for bounded small-sample proportions.
3. **Information Theory:** Shannon entropy (`entropy`, `entropy_analysis`) and Bayesian Beta-Binomial posterior tracking (`bayesian_posterior_mean`).
4. **Dependence & Runs Tests:** First-order Markov `transition_matrix`, `runs_test`, `runs_test_numbers`, and `poker_test`.
5. **Research Audit Safeguards (`analytics/research_audit.py`):**
   - Computes effective independent model count (`N_eff`) correcting for correlated predictions across ensembles.
   - Enforces retrospective chronological holdout splits (`train -> calibration -> holdout`) with zero future leakage.
   - Evaluates probabilistic calibration using Brier score, Log Loss, and Expected Calibration Error (ECE).
