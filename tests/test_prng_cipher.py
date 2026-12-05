"""Unit and regression tests for PRNG Cryptanalysis and Entropy Audit Engine."""

import random
from analytics.prng_cipher import (
    MersenneTwisterCipher,
    LinearCongruentialInverter,
    EntropyAuditor,
    PRNGCipherEngine,
    PRNGAnalysisReport,
)


def test_mt19937_untemper_invertibility():
    """Verify that untemper exactly reverses tempering for any 32-bit integer."""
    cipher = MersenneTwisterCipher()
    test_values = [0, 1, 0x12345678, 0xDEADBEEF, 0xFFFFFFFF, 2147483647]
    for val in test_values:
        tempered = cipher.temper(val)
        untempered = cipher.untemper(tempered)
        assert untempered == val, f"Untempering failed for {hex(val)}: got {hex(untempered)}"


def test_mt19937_state_reconstruction_predicts_future():
    """Verify that cloning 624 32-bit outputs predicts future sequence with 100% accuracy."""
    rng = random.Random(42)
    cipher = MersenneTwisterCipher()

    # Generate 624 32-bit random integers (using getrandbits(32))
    observed = [rng.getrandbits(32) for _ in range(624)]

    cloned_generator = cipher.clone_from_outputs(observed)

    # Next 10 outputs must match exactly
    expected_next = [rng.getrandbits(32) for _ in range(10)]
    predicted_next = [cloned_generator.getrandbits(32) for _ in range(10)]

    assert predicted_next == expected_next


def test_lcg_inversion():
    """Verify Linear Congruential Generator next-state prediction."""
    # Standard glibc LCG parameters: m = 2^31, a = 1103515245, c = 12345
    m = 2**31
    a = 1103515245
    c = 12345
    inverter = LinearCongruentialInverter(a=a, c=c, m=m)

    x0 = 12345678
    x1 = (a * x0 + c) % m
    x2 = (a * x1 + c) % m

    pred_x2 = inverter.predict_next(x1)
    assert pred_x2 == x2


def test_entropy_auditor_on_uniform_vs_biased():
    """Verify entropy auditor discriminates uniform vs degenerate non-random sequences."""
    auditor = EntropyAuditor()

    # Biased stream: constant or highly repetitive
    biased = [1, 1, 1, 1, 1, 2, 1, 1, 1, 1] * 20
    biased_metrics = auditor.audit(biased)
    assert biased_metrics["approx_entropy"] < 0.5
    assert biased_metrics["is_random_candidate"] is False

    # High-entropy uniform stream
    rng = random.Random(999)
    uniform = [rng.randint(0, 9) for _ in range(300)]
    uniform_metrics = auditor.audit(uniform)
    assert uniform_metrics["approx_entropy"] > 0.6
    assert uniform_metrics["monobit_p_value"] > 0.001


def test_prng_cipher_engine_analysis_report():
    """Verify PRNGCipherEngine produces a valid PRNGAnalysisReport on live-like streams."""
    engine = PRNGCipherEngine()
    sample_draws = [7, 2, 4, 9, 1, 0, 5, 8, 3, 6] * 15
    report = engine.analyze_stream(sample_draws)

    assert isinstance(report, PRNGAnalysisReport)
    assert report.total_samples == len(sample_draws)
    assert report.status in {"SEARCHING", "SOLVED", "UNSOLVABLE"}
    assert 0.0 <= report.entropy_score <= 1.0
