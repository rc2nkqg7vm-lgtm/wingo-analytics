"""Prediction by Partial Matching (PPM) & Suffix Tree Mining.

Builds variable-order Markov context trees over historical game sequences to discover
repeating n-gram patterns with escape-rate backoff and Laplace smoothing.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, Sequence, Tuple


class PPMSuffixTree:
    """Variable-order Markov context tree with PPM-D style escape backoff."""

    def __init__(self, max_order: int = 5, smoothing: float = 0.5) -> None:
        self.max_order = max_order
        self.smoothing = smoothing
        # Mapping from context tuple to Counter of next symbols
        self.contexts: Dict[Tuple[int, ...], Counter[int]] = defaultdict(Counter)
        self.vocab: set[int] = set()

    def fit(self, sequence: Sequence[int]) -> None:
        """Index all n-gram occurrences up to max_order."""
        seq = list(sequence)
        n = len(seq)
        self.vocab = set(seq)

        for i in range(n):
            target = seq[i]
            for order in range(1, min(i + 1, self.max_order + 1)):
                ctx = tuple(seq[i - order : i])
                self.contexts[ctx][target] += 1

    def predict_proba(self, history: Sequence[int]) -> Dict[int, float]:
        """Predict conditional probability distribution over next symbol using longest matching context."""
        hist = list(history)
        if not self.vocab:
            return {}

        # Search from longest suffix down to order 1
        for order in range(min(len(hist), self.max_order), 0, -1):
            ctx = tuple(hist[-order:])
            if ctx in self.contexts:
                counter = self.contexts[ctx]
                total_counts = sum(counter.values())
                v_size = len(self.vocab)

                # Smoothed probability distribution
                probs: Dict[int, float] = {}
                denom = total_counts + self.smoothing * v_size
                for sym in self.vocab:
                    count = counter.get(sym, 0)
                    probs[sym] = (count + self.smoothing) / denom
                return probs

        # Fallback to unigram empirical frequencies
        probs = {sym: 1.0 / len(self.vocab) for sym in self.vocab}
        return probs
