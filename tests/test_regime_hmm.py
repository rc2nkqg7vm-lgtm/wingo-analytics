"""Unit tests for 3-State Latent Regime Hidden Markov Model (HMM)."""

from analytics.regime_hmm import WinGoRegimeHMM


def test_regime_hmm_short_input():
    hmm = WinGoRegimeHMM()
    res = hmm.decode_regime(["Big", "Small"])
    assert res["active_regime"] == "DIFFUSION"
    assert res["streak_bias"] == 0.0


def test_regime_hmm_detects_momentum_streak():
    hmm = WinGoRegimeHMM()
    # Strong streak of 8 Bigs in a row
    streak_draws = ["Big"] * 8
    res = hmm.decode_regime(streak_draws)
    assert res["active_regime"] == "MOMENTUM"
    assert res["regime_probs"]["MOMENTUM"] > 0.70
    assert res["p_repeat"] > 0.60
    assert res["current_streak"] == 8
    assert res["streak_bias"] > 0.0


def test_regime_hmm_detects_alternation_chop():
    hmm = WinGoRegimeHMM()
    # Alternating sequence: Big, Small, Big, Small...
    chop_draws = ["Big", "Small"] * 6
    res = hmm.decode_regime(chop_draws)
    assert res["active_regime"] == "ALTERNATION"
    assert res["regime_probs"]["ALTERNATION"] > 0.70
    assert res["p_switch"] > 0.60
    assert res["current_streak"] == 1


def test_regime_hmm_numeric_inputs():
    hmm = WinGoRegimeHMM()
    # Binary 1 = Big, 0 = Small
    nums = [1, 1, 1, 1, 1, 1, 1]
    res = hmm.decode_regime(nums)
    assert res["active_regime"] == "MOMENTUM"
    assert res["current_streak"] == 7
