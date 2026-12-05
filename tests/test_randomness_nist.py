"""Unit tests for NIST SP 800-22 Cryptographic Randomness Tests.

Covers:
- Discrete Fourier Transform (DFT) Spectral Test
- Approximate Entropy (ApEn) Test
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analytics.randomness import approximate_entropy_test, spectral_dft_test


class TestNISTSpectralDFT:
    """Tests for the NIST SP 800-22 Discrete Fourier Transform (Spectral) Test."""

    def test_insufficient_data_returns_none(self) -> None:
        """DFT requires at least 16 data points."""
        short_df = pd.DataFrame({"number": [1, 2, 3], "big_small": ["Small", "Small", "Small"]})
        assert spectral_dft_test(short_df) is None
        assert spectral_dft_test(None) is None  # type: ignore[arg-type]
        assert spectral_dft_test(pd.DataFrame()) is None

    def test_pseudo_random_sequence_passes(self) -> None:
        """A pseudo-random uniform sequence should show no periodic spectral spikes."""
        rng = np.random.default_rng(seed=42)
        n = 300
        numbers = rng.integers(0, 10, size=n)
        bs = ["Big" if num >= 5 else "Small" for num in numbers]
        df = pd.DataFrame({"number": numbers, "big_small": bs})

        res = spectral_dft_test(df, metric="big_small")
        assert res is not None
        assert res["n"] == n
        assert res["metric"] == "big_small"
        assert "observed_below_threshold" in res
        assert "expected_below_threshold" in res
        assert "statistic" in res
        assert 0.0 <= res["p_value"] <= 1.0
        assert "conclusion" in res
        # For seed 42, random sequence should pass null (p >= 0.01)
        assert res["p_value"] >= 0.01

    def test_periodic_sequence_triggers_rejection(self) -> None:
        """A strictly periodic alternating sequence must be flagged as non-random."""
        n = 256
        # Repeating alternating Big / Small pattern
        bs = ["Big", "Small"] * (n // 2)
        numbers = [7 if x == "Big" else 2 for x in bs]
        df = pd.DataFrame({"number": numbers, "big_small": bs})

        res = spectral_dft_test(df, metric="big_small")
        assert res is not None
        # Severe spectral spike expected -> p_value < 0.01
        assert res["p_value"] < 0.01
        assert "Significant periodic component detected" in res["conclusion"]

    def test_parity_metric(self) -> None:
        """Test spectral test using parity (odd/even) metric."""
        rng = np.random.default_rng(seed=101)
        numbers = rng.integers(0, 10, size=200)
        df = pd.DataFrame({"number": numbers})

        res = spectral_dft_test(df, metric="parity")
        assert res is not None
        assert res["metric"] == "parity"
        assert res["n"] == 200
        assert 0.0 <= res["p_value"] <= 1.0


class TestNISTApproximateEntropy:
    """Tests for the NIST SP 800-22 Approximate Entropy (ApEn) Test."""

    def test_insufficient_data_returns_none(self) -> None:
        """ApEn requires n >= 2^(m+2). For m=2, min_rows is 32."""
        short_df = pd.DataFrame({"number": list(range(10))})
        assert approximate_entropy_test(short_df, m=2) is None
        assert approximate_entropy_test(None) is None  # type: ignore[arg-type]

    def test_pseudo_random_sequence_passes(self) -> None:
        """Pseudo-random Bernoulli sequence yields ApEn close to ln(2) ~ 0.69315."""
        rng = np.random.default_rng(seed=123)
        n = 500
        numbers = rng.integers(0, 10, size=n)
        bs = ["Big" if num >= 5 else "Small" for num in numbers]
        df = pd.DataFrame({"number": numbers, "big_small": bs})

        res = approximate_entropy_test(df, m=2)
        assert res is not None
        assert res["n"] == n
        assert res["m"] == 2
        assert "apen" in res
        # ApEn for random binary sequence should be near ln(2) ~ 0.693; NIST SP 800-22 uses df = 2^m
        assert 0.5 <= res["apen"] <= 0.75
        assert res["df"] == 4
        assert 0.0 <= res["p_value"] <= 1.0
        assert res["p_value"] >= 0.01

    def test_repetitive_pattern_triggers_rejection(self) -> None:
        """A repeated fixed pattern (e.g. 010101) creates extreme pattern concentration."""
        n = 256
        # Repeating pattern 1, 0, 1, 0...
        bits = [1, 0] * (n // 2)
        df = pd.DataFrame({"number": bits, "big_small": ["Big" if b else "Small" for b in bits]})

        res = approximate_entropy_test(df, m=2)
        assert res is not None
        # Severe departure -> p_value < 0.01
        assert res["p_value"] < 0.01
        assert "Non-uniform pattern frequencies detected" in res["conclusion"]

    def test_custom_block_length_m(self) -> None:
        """ApEn with m=3."""
        rng = np.random.default_rng(seed=999)
        n = 600
        numbers = rng.integers(0, 10, size=n)
        df = pd.DataFrame({"number": numbers})

        res = approximate_entropy_test(df, m=3)
        assert res is not None
        assert res["m"] == 3
        assert res["df"] == 2 ** 3  # 8 under NIST SP 800-22 ApEn definition
        assert 0.0 <= res["p_value"] <= 1.0

    def test_apen_null_fpr_calibration(self) -> None:
        """Empirical null rejection rate of ApEn(m=2) should stay well below 15% at alpha=0.05."""
        rng = np.random.default_rng(2026)
        rejects = 0
        trials = 100
        for _ in range(trials):
            nums = rng.integers(0, 10, size=300)
            res = approximate_entropy_test(pd.DataFrame({"number": nums}), m=2)
            assert res is not None
            if res["p_value"] < 0.05:
                rejects += 1
        assert rejects <= 12, f"ApEn null FPR too high: {rejects}/{trials}"


def test_spectral_dft_excludes_dc_handles_odd_n_and_isolates_gaps() -> None:
    import pandas as pd
    from analytics.randomness import spectral_dft_test
    from core.ingest import normalize_records

    b1 = pd.DataFrame({
        "period": [f"20261101{i:04d}" for i in range(1, 151)],
        "number": ([0, 5] * 75),
        "big_small": (["Small", "Big"] * 75),
    })
    b2 = pd.DataFrame({
        "period": [f"20261101{i:04d}" for i in range(300, 451)],
        "number": ([0, 5] * 76)[:151],
        "big_small": (["Small", "Big"] * 76)[:151],
    })
    df, _ = normalize_records(pd.concat([b1, b2], ignore_index=True))
    res = spectral_dft_test(df, metric="big_small")
    assert res is not None
    assert res["n"] == 301
    assert res["contiguous_segments"] == 2
    # DC bin s[0] excluded and odd/even lengths use (nb - 1) // 2 => 74 + 75 = 149 bins
    assert res["expected_below_threshold"] == round(0.95 * 149, 2)


def test_serial_correlation_isolates_gaps_and_channels() -> None:
    import pandas as pd
    from analytics.randomness import serial_correlation_test
    from core.ingest import normalize_records

    ch_a = pd.DataFrame({
        "period": [f"20261101{i:04d}" for i in range(1, 61)],
        "channel_id": ["chan_a"] * 60,
        "number": [0, 9] * 30,
    })
    ch_b = pd.DataFrame({
        "period": [f"20261101{i:04d}" for i in range(1, 61)],
        "channel_id": ["chan_b"] * 60,
        "number": [9, 0] * 30,
    })
    interleaved = pd.concat([ch_a, ch_b], ignore_index=True).sort_values("period")
    df, _ = normalize_records(interleaved)
    res = serial_correlation_test(df, lag=1)
    assert res is not None
    assert res["contiguous_segments"] == 2
    assert res["n_pairs"] == 118
    assert res["statistic"] > 100.0
    assert res["p_value"] < 1e-6


def test_apen_constant_all_big_rejects_without_fallback() -> None:
    import pandas as pd
    from analytics.randomness import approximate_entropy_test
    from core.ingest import normalize_records

    raw = pd.DataFrame({
        "period": [f"20261101{i:04d}" for i in range(1, 151)],
        "number": [9] * 150,
        "big_small": ["Big"] * 150,
        "colors": ["green"] * 150,
    })
    df, _ = normalize_records(raw)
    res = approximate_entropy_test(df, m=2, metric="big_small")
    assert res is not None
    assert res["metric"] == "big_small"
    assert res["apen"] == 0.0
    assert res["p_value"] < 0.01


def test_poker_and_gap_isolate_contiguous_blocks() -> None:
    import pandas as pd
    from analytics.randomness import gap_test, poker_test
    from core.ingest import normalize_records

    b1 = pd.DataFrame({
        "period": [f"20261101{i:04d}" for i in range(1, 201)],
        "number": [i % 10 for i in range(200)],
    })
    b2 = pd.DataFrame({
        "period": [f"20261101{i:04d}" for i in range(500, 700)],
        "number": [i % 10 for i in range(200)],
    })
    df, _ = normalize_records(pd.concat([b1, b2], ignore_index=True))

    poker = poker_test(df, group_size=5)
    assert poker is not None
    assert poker["contiguous_segments"] == 2
    assert poker["n_groups"] == 80

    gap = gap_test(df, digit=3)
    assert gap is not None
    assert gap["test_method"] == "grouped_discrete_chi2"
    assert gap["cochran_adequate"] is True
    assert gap["n_gaps"] == 38
    assert gap["mean_gap"] == 10.0
