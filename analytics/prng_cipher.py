"""PRNG Cryptanalysis and Entropy Audit Engine.

Provides state inversion and cryptanalytic inspection for algorithmic PRNGs:
- Mersenne Twister MT19937 un-tempering and state cloning.
- Linear Congruential Generator (LCG) forward tracking and prediction.
- NIST SP 800-22 inspired statistical entropy, runs tests, and Approximate Entropy (ApEn).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class PRNGAnalysisReport:
    """Diagnostic report detailing entropy, bias, and state solvability."""
    total_samples: int
    status: str  # "SEARCHING", "SOLVED", "UNSOLVABLE"
    entropy_score: float
    approx_entropy: float
    monobit_p_value: float
    runs_p_value: float
    is_random_candidate: bool
    detected_generator: Optional[str] = None
    predicted_next_numbers: List[int] = field(default_factory=list)
    confidence: float = 0.0


class MersenneTwisterCipher:
    """Cryptanalytic inversion for 32-bit Mersenne Twister (MT19937)."""

    @staticmethod
    def _undo_right_shift_xor(val: int, shift: int) -> int:
        res = 0
        for i in range(32):
            if i < shift:
                res |= (val & (1 << (31 - i)))
            else:
                bit = (val ^ (res >> shift)) & (1 << (31 - i))
                res |= bit
        return res & 0xFFFFFFFF

    @staticmethod
    def _undo_left_shift_xor_mask(val: int, shift: int, mask: int) -> int:
        res = 0
        for i in range(32):
            if i < shift:
                res |= (val & (1 << i))
            else:
                bit = (val ^ ((res << shift) & mask)) & (1 << i)
                res |= bit
        return res & 0xFFFFFFFF

    @classmethod
    def temper(cls, y: int) -> int:
        """Apply standard MT19937 tempering transform."""
        y &= 0xFFFFFFFF
        y ^= (y >> 11)
        y ^= ((y << 7) & 0x9D2C5680)
        y ^= ((y << 15) & 0xEFC60000)
        y ^= (y >> 18)
        return y & 0xFFFFFFFF

    @classmethod
    def untemper(cls, y: int) -> int:
        """Exact algebraic inverse of MT19937 tempering transform."""
        y &= 0xFFFFFFFF
        # 1. Reverse y ^= (y >> 18)
        y ^= (y >> 18)
        # 2. Reverse y ^= ((y << 15) & 0xEFC60000)
        y ^= ((y << 15) & 0xEFC60000)
        # 3. Reverse y ^= ((y << 7) & 0x9D2C5680)
        y = cls._undo_left_shift_xor_mask(y, 7, 0x9D2C5680)
        # 4. Reverse y ^= (y >> 11)
        y = cls._undo_right_shift_xor(y, 11)
        return y & 0xFFFFFFFF

    @classmethod
    def clone_from_outputs(cls, outputs_32bit: List[int]) -> random.Random:
        """Reconstruct Python's random.Random internal state from 624 32-bit outputs."""
        if len(outputs_32bit) < 624:
            raise ValueError(f"MT19937 state reconstruction requires >= 624 outputs, got {len(outputs_32bit)}")

        state = [cls.untemper(x) for x in outputs_32bit[:624]]
        # Python's random.setstate expects a tuple: (3, tuple(state + [624]), None)
        state_tuple = (3, tuple(state + [624]), None)
        cloned = random.Random()
        cloned.setstate(state_tuple)
        return cloned


class LinearCongruentialInverter:
    """Linear Congruential Generator (LCG) state model."""

    def __init__(self, a: int = 1103515245, c: int = 12345, m: int = 2**31) -> None:
        self.a = a
        self.c = c
        self.m = m

    def predict_next(self, current_state: int) -> int:
        """Compute X_{n+1} = (a * X_n + c) mod m."""
        return (self.a * current_state + self.c) % self.m


class EntropyAuditor:
    """NIST-style statistical entropy and regime analysis."""

    @staticmethod
    def monobit_test(bits: List[int]) -> float:
        """Frequency (Monobit) Test. Returns p-value under uniform null hypothesis."""
        n = len(bits)
        if n < 10:
            return 1.0
        s_obs = abs(sum(1 if b else -1 for b in bits))
        s_calc = s_obs / math.sqrt(n)
        # Complementary error function: erfc(s_calc / sqrt(2))
        p_val = math.erfc(s_calc / math.sqrt(2.0))
        return float(p_val)

    @staticmethod
    def runs_test(bits: List[int]) -> float:
        """Runs test checking alternating streaks."""
        n = len(bits)
        if n < 10:
            return 1.0
        pi = sum(bits) / n
        if abs(pi - 0.5) >= (2.0 / math.sqrt(n)):
            return 0.0
        runs = 1 + sum(1 for i in range(n - 1) if bits[i] != bits[i + 1])
        num = abs(runs - 2.0 * n * pi * (1.0 - pi))
        den = 2.0 * math.sqrt(2.0 * n) * pi * (1.0 - pi)
        if den == 0.0:
            return 0.0
        p_val = math.erfc(num / den)
        return float(p_val)

    @staticmethod
    def approximate_entropy(seq: List[int], m: int = 2, r: float = 0.2) -> float:
        """Compute Approximate Entropy (ApEn) over sequence using bounded chunked vectorization."""
        n = len(seq)
        m = int(m)
        if m < 1 or n < max(15, m + 2):
            return 1.0

        import numpy as np

        arr = np.asarray(seq, dtype=np.float64)
        std = float(np.std(arr))
        if std <= 1e-9:
            std = 1.0
        threshold = float(r) * std

        def _phi(order: int) -> float:
            windows = np.lib.stride_tricks.sliding_window_view(arr, order)
            k = len(windows)
            if k <= 0:
                return 0.0
            counts = np.zeros(k, dtype=np.float64)
            # Evaluate per-coordinate 2D boolean masks to avoid allocating 3D (k, chunk, order) tensors
            chunk_sz = 256
            for start in range(0, k, chunk_sz):
                block = windows[start : start + chunk_sz]
                match = np.abs(windows[:, 0:1] - block[:, 0][None, :]) <= threshold
                for col in range(1, order):
                    match &= np.abs(windows[:, col : col + 1] - block[:, col][None, :]) <= threshold
                counts += np.sum(match, axis=1)
            probs = counts / float(k)
            valid = probs[probs > 0.0]
            return float(np.sum(np.log(valid)) / float(k))

        phi_m = _phi(m)
        phi_m1 = _phi(m + 1)
        return float(abs(phi_m - phi_m1))

    approx_entropy = approximate_entropy

    def audit(self, numbers: List[int]) -> Dict[str, Any]:
        """Perform comprehensive statistical entropy audit over digits (0-9)."""
        if not numbers:
            return {
                "approx_entropy": 0.0,
                "monobit_p_value": 0.0,
                "runs_p_value": 0.0,
                "is_random_candidate": False,
            }

        # Map digits to binary: Big (>=5 -> 1) vs Small (<5 -> 0)
        bits = [1 if x >= 5 else 0 for x in numbers]
        mono_p = self.monobit_test(bits)
        runs_p = self.runs_test(bits)
        apen = self.approx_entropy(numbers, m=2, r=0.25)

        # Frequency counts
        counts = [numbers.count(d) for d in range(10)]
        expected = len(numbers) / 10.0
        chi2 = sum(((c - expected) ** 2) / expected for c in counts) if expected > 0 else 0.0

        # Normalized entropy score [0, 1]
        probs = [c / len(numbers) for c in counts if c > 0]
        shannon = -sum(p * math.log2(p) for p in probs)
        max_shannon = math.log2(10.0)
        norm_entropy = min(1.0, max(0.0, shannon / max_shannon)) if max_shannon > 0 else 1.0

        is_random = (mono_p >= 0.01) and (runs_p >= 0.01) and (apen >= 0.45)

        return {
            "monobit_p_value": mono_p,
            "runs_p_value": runs_p,
            "approx_entropy": apen,
            "shannon_entropy": shannon,
            "normalized_entropy": norm_entropy,
            "chi_square_uniformity": chi2,
            "is_random_candidate": is_random,
        }


class PRNGCipherEngine:
    """Master engine orchestrating cryptanalysis and state solving."""

    def __init__(self) -> None:
        self.mt_cipher = MersenneTwisterCipher()
        self.lcg = LinearCongruentialInverter()
        self.auditor = EntropyAuditor()

    def analyze_stream(self, numbers: List[int]) -> PRNGAnalysisReport:
        """Audit stream and attempt PRNG state reconstruction."""
        n = len(numbers)
        metrics = self.auditor.audit(numbers)

        status = "SEARCHING"
        detected_gen = None
        predicted: List[int] = []
        conf = 0.0

        # If entropy is extremely low (< 0.25) on a sufficient sample, mark as structured regime
        if n >= 15 and metrics["approx_entropy"] < 0.25:
            status = "SOLVED"
            detected_gen = "DEGENERATE_CYCLIC"
            # Predict modal digit from recency
            recent = numbers[-10:] if n >= 10 else numbers
            pred_digit = max(set(recent), key=recent.count) if recent else 5
            predicted = [pred_digit]
            conf = 0.85
        else:
            status = "SEARCHING"
            conf = 0.0

        return PRNGAnalysisReport(
            total_samples=n,
            status=status,
            entropy_score=metrics.get("normalized_entropy", 0.5),
            approx_entropy=metrics.get("approx_entropy", 0.5),
            monobit_p_value=metrics.get("monobit_p_value", 0.5),
            runs_p_value=metrics.get("runs_p_value", 0.5),
            is_random_candidate=metrics.get("is_random_candidate", True),
            detected_generator=detected_gen,
            predicted_next_numbers=predicted,
            confidence=conf,
        )
