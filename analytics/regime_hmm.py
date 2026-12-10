"""3-State Latent Regime Hidden Markov Model (HMM) for WinGo Draw Dynamics.

Decodes sequence dynamics into three distinct behavioral regimes:
1. MOMENTUM (Streak Regime): High persistence; draws tend to repeat the previous outcome.
2. ALTERNATION (Chop Regime): High oscillation; draws tend to flip between Big and Small.
3. DIFFUSION (Noise Regime): High entropy; outcomes approximate independent 50/50 coin flips.

Eliminates the Gambler's Fallacy by informing the ensemble whether a streak should be followed,
opposed, or passed.
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np


class WinGoRegimeHMM:
    """3-State Hidden Markov Model for WinGo Size Regime Decoding."""

    REGIME_NAMES = ("MOMENTUM", "ALTERNATION", "DIFFUSION")

    def __init__(
        self,
        momentum_persistence: float = 0.72,
        chop_persistence: float = 0.72,
        diffusion_persistence: float = 0.60,
    ) -> None:
        # State transition probability matrix A (3x3): [from_state, to_state]
        # States: 0 = MOMENTUM, 1 = ALTERNATION, 2 = DIFFUSION
        rem_m = (1.0 - momentum_persistence) / 2.0
        rem_c = (1.0 - chop_persistence) / 2.0
        rem_d = (1.0 - diffusion_persistence) / 2.0

        self.trans_mat = np.array(
            [
                [momentum_persistence, rem_m, rem_m],
                [rem_c, chop_persistence, rem_c],
                [rem_d, rem_d, diffusion_persistence],
            ],
            dtype=np.float64,
        )
        self._base_trans_mat = self.trans_mat.copy()

        # Emission matrix B (3x2): P(Observation | State)
        # Observation: 0 = Switch / Alternation (Y_t != Y_{t-1}), 1 = Repeat / Continuation (Y_t == Y_{t-1})
        self.emission_mat = np.array(
            [
                [0.18, 0.82],  # State 0 (MOMENTUM): 82% repeat, 18% switch
                [0.82, 0.18],  # State 1 (ALTERNATION): 18% repeat, 82% switch
                [0.50, 0.50],  # State 2 (DIFFUSION): 50% repeat, 50% switch
            ],
            dtype=np.float64,
        )

        # Stationary / Initial prior
        self.prior = np.array([0.35, 0.35, 0.30], dtype=np.float64)

    @staticmethod
    def _to_binary_sizes(sizes: Sequence[int | str]) -> np.ndarray:
        """Convert heterogeneous sizes (Big/Small strings, 0..9 digits, or 0/1 ints) to binary 0/1 ints."""
        # Detect whether input is draw digits 0..9 or binary 0/1 labels
        has_digits_above_one = False
        parsed_vals: list[int] = []
        for s in sizes:
            if s is None or (isinstance(s, float) and not math.isfinite(s)):
                continue
            if isinstance(s, str):
                clean = s.strip().lower()
                if clean in {"big", "b", "small", "s"}:
                    parsed_vals.append(1 if clean.startswith("b") else 0)
                    continue
                try:
                    num = int(float(clean))
                except ValueError:
                    continue
            else:
                try:
                    num = int(s)
                except (TypeError, ValueError):
                    continue
            if num > 1:
                has_digits_above_one = True
            parsed_vals.append(num)

        out = [
            (1 if val >= 5 else 0) if has_digits_above_one else (1 if val >= 1 else 0)
            for val in parsed_vals
            if val is not None
        ]
        return np.asarray(out, dtype=np.int64)

    def fit(self, digits: Sequence[int | str]) -> "WinGoRegimeHMM":
        """Fit empirical persistence priors from historical sequence."""
        self.trans_mat = self._base_trans_mat.copy()
        arr = self._to_binary_sizes(digits)
        if len(arr) >= 10:
            switches = float(np.sum(arr[1:] != arr[:-1]))
            repeats = float(len(arr) - 1) - switches
            p_rep = repeats / max(1.0, float(len(arr) - 1))
            if p_rep > 0.60:
                p00 = min(0.85, 0.70 + 0.20 * (p_rep - 0.5))
                rem0 = (1.0 - p00) / 2.0
                self.trans_mat[0] = np.array([p00, rem0, rem0], dtype=np.float64)
            elif p_rep < 0.40:
                p11 = min(0.85, 0.70 + 0.20 * (0.5 - p_rep))
                rem1 = (1.0 - p11) / 2.0
                self.trans_mat[1] = np.array([rem1, p11, rem1], dtype=np.float64)
        return self

    def predict_regime(self, digits: Sequence[int | str]) -> str:
        """Predict the active regime name: 'MOMENTUM', 'ALTERNATION', or 'DIFFUSION'."""
        res = self.decode_regime(digits)
        return str(res.get("active_regime", "DIFFUSION"))

    def predict_regime_posterior(self, digits: Sequence[int | str]) -> np.ndarray:
        """Return 3-element posterior probability array [p_momentum, p_alternation, p_diffusion]."""
        res = self.decode_regime(digits)
        probs = res.get("regime_probs", {})
        return np.array([
            probs.get("MOMENTUM", 0.33),
            probs.get("ALTERNATION", 0.33),
            probs.get("DIFFUSION", 0.34),
        ], dtype=np.float64)

    def decode_regime(self, sizes: Sequence[int | str]) -> dict[str, Any]:
        """Decode the active regime and compute forward probabilities.

        Parameters
        ----------
        sizes : Sequence of binary sizes (0 for Small, 1 for Big, or string labels).

        Returns
        -------
        Dictionary containing active_regime, regime_probs, p_repeat, and streak_bias.
        """
        arr = self._to_binary_sizes(sizes)
        n = len(arr)
        if n < 3:
            return {
                "active_regime": "DIFFUSION",
                "confidence": 0.50,
                "regime_probs": {"MOMENTUM": 0.333, "ALTERNATION": 0.333, "DIFFUSION": 0.334},
                "p_repeat": 0.50,
                "p_switch": 0.50,
                "current_streak": 1,
                "streak_bias": 0.0,
                "viterbi_state": "DIFFUSION",
            }

        # Compute transitions: 1 if Y_t == Y_{t-1} (Repeat), 0 if Y_t != Y_{t-1} (Switch)
        transitions = (arr[1:] == arr[:-1]).astype(np.int64)
        t_len = len(transitions)

        # Forward algorithm with scaling to prevent numeric underflow
        T = t_len
        alpha = np.zeros((T, 3), dtype=np.float64)
        c = np.zeros(T, dtype=np.float64)

        # Initialization at t=0
        obs0 = transitions[0]
        alpha[0] = self.prior * self.emission_mat[:, obs0]
        c[0] = float(alpha[0].sum())
        if c[0] > 1e-12:
            alpha[0] /= c[0]
        else:
            alpha[0] = np.full(3, 1.0 / 3.0)

        # Forward induction
        for t in range(1, T):
            obs_t = transitions[t]
            pred_state = np.dot(alpha[t - 1], self.trans_mat)
            alpha[t] = pred_state * self.emission_mat[:, obs_t]
            c[t] = float(alpha[t].sum())
            if c[t] > 1e-12:
                alpha[t] /= c[t]
            else:
                alpha[t] = np.full(3, 1.0 / 3.0)

        # Final forward regime distribution P(S_T | Obs)
        final_probs = alpha[-1]
        best_state_idx = int(np.argmax(final_probs))
        active_regime = self.REGIME_NAMES[best_state_idx]
        confidence = float(final_probs[best_state_idx])

        # Viterbi decoding for maximum-likelihood path
        delta = np.zeros((T, 3), dtype=np.float64)
        psi = np.zeros((T, 3), dtype=np.int64)
        delta[0] = np.log(np.clip(self.prior * self.emission_mat[:, obs0], 1e-12, 1.0))

        for t in range(1, T):
            obs_t = transitions[t]
            for j in range(3):
                seq_probs = delta[t - 1] + np.log(np.clip(self.trans_mat[:, j], 1e-12, 1.0))
                psi[t, j] = int(np.argmax(seq_probs))
                delta[t, j] = float(np.max(seq_probs)) + math.log(max(1e-12, float(self.emission_mat[j, obs_t])))

        # Backtrack Viterbi
        vit_path = np.zeros(T, dtype=np.int64)
        vit_path[-1] = int(np.argmax(delta[-1]))
        for t in range(T - 2, -1, -1):
            vit_path[t] = psi[t + 1, vit_path[t + 1]]

        vit_state = self.REGIME_NAMES[vit_path[-1]]

        # Compute current streak of identical sizes at tail
        last_val = arr[-1]
        cur_streak = 1
        for idx in range(n - 2, -1, -1):
            if arr[idx] == last_val:
                cur_streak += 1
            else:
                break

        # Dynamic expected probability that the next draw repeats the last draw:
        # P(Repeat | Obs) = sum_i P(S_{t+1}=i | Obs) * P(Repeat | S_{t+1}=i)
        next_state_dist = np.dot(final_probs, self.trans_mat)
        p_repeat = float(np.sum(next_state_dist * self.emission_mat[:, 1]))
        p_switch = float(np.sum(next_state_dist * self.emission_mat[:, 0]))

        # Streak bias calculation:
        # Positive bias favors continuation (Big if streak was Big, Small if streak was Small)
        # Negative bias favors mean-reversion
        if active_regime == "MOMENTUM":
            # In momentum regime, reinforce continuation proportionally to confidence
            streak_bias = (p_repeat - 0.50) * min(1.0, 0.4 + 0.15 * cur_streak)
        elif active_regime == "ALTERNATION":
            # In alternation regime, reinforce alternating the last draw
            streak_bias = (0.50 - p_switch) * 0.50
        else:
            streak_bias = 0.0

        return {
            "active_regime": active_regime,
            "confidence": round(confidence, 4),
            "regime_probs": {
                "MOMENTUM": round(float(final_probs[0]), 4),
                "ALTERNATION": round(float(final_probs[1]), 4),
                "DIFFUSION": round(float(final_probs[2]), 4),
            },
            "p_repeat": round(p_repeat, 4),
            "p_switch": round(p_switch, 4),
            "current_streak": cur_streak,
            "streak_bias": round(float(streak_bias), 4),
            "viterbi_state": vit_state,
        }
