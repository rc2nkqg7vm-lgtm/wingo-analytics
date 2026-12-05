"""Multi-Parameter Adaptive Variable-Order Markov Engine for WinGo Analytics.

Combines variable-order Dirichlet-smoothed transition tables (orders 0..K),
exponential recency decay half-life weighting, Chapman-Kolmogorov h-step horizon
propagation, and causal constant calibration across all historical and live draws.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    t = max(0.05, float(temperature))
    scaled = logits / t
    scaled = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp_v = np.exp(np.clip(scaled, -30.0, 30.0))
    denom = np.sum(exp_v, axis=-1, keepdims=True)
    return exp_v / np.maximum(denom, 1e-12)


def _digit_probs_to_derived(digit_probs: np.ndarray) -> dict[str, float]:
    """Derive coherent Big/Small and Color probabilities directly from 10-digit distribution."""
    p = np.asarray(digit_probs, dtype=np.float64)
    p = np.clip(p, 1e-6, 1.0)
    p = p / max(1e-12, float(p.sum()))

    p_big = float(p[5:10].sum())
    p_small = float(p[0:5].sum())
    p_red = float(p[[0, 2, 4, 6, 8]].sum())
    p_green = float(p[[1, 3, 5, 7, 9]].sum())
    p_violet = float(p[[0, 5]].sum())
    return {
        "big": p_big,
        "small": p_small,
        "red": p_red,
        "green": p_green,
        "violet": p_violet,
    }


@dataclass(frozen=True)
class MarkovHyperParams:
    max_order: int = 5
    alpha: float = 1.25
    decay_halflife: int = 600
    temperature: float = 1.0
    order_power: float = 1.15


class MultiParamMarkovModel:
    """Variable-order adaptive Markov predictor for Next-1..Next-5 draws and benchmark integration.

    Tracks:
    - Digit transition tables C_k(context -> d_next in 0..9) for orders k=0..max_order
    - Binary Size transition tables B_k(bs_context -> {0,1}) for orders k=1..max_order
    - Color transition tables M_k(color_context -> {red,green,violet})
    - Continuous recency weights w_age = 0.5 ** (age / decay_halflife)
    - Causal log-loss/Brier optimization of (alpha, decay_halflife, temperature) constants
    """

    def __init__(
        self,
        *,
        max_order: int = 5,
        alpha: float = 1.25,
        decay_halflife: int = 600,
        temperature: float = 1.0,
        order_power: float = 1.15,
        calibrate_constants: bool = True,
        random_state: int = 42,
    ) -> None:
        self.params = MarkovHyperParams(
            max_order=int(max(1, min(7, max_order))),
            alpha=float(max(0.05, alpha)),
            decay_halflife=int(max(25, decay_halflife)),
            temperature=float(max(0.25, temperature)),
            order_power=float(max(0.5, order_power)),
        )
        self.calibrate_constants = bool(calibrate_constants)
        self.random_state = int(random_state)

        self._digit_history: list[int] = []
        self._digit_tables: list[dict[tuple[int, ...], np.ndarray]] = []
        self._bs_tables: list[dict[tuple[int, ...], np.ndarray]] = []
        self._digit_marginal: np.ndarray = np.full(10, 0.1, dtype=np.float64)
        self._bs_marginal: np.ndarray = np.full(2, 0.5, dtype=np.float64)
        self._calibration_report: dict[str, Any] = {}

        # Tabular fallback head so MODEL_CATALOG benchmark fits seamlessly on X_np
        self._scaler = StandardScaler()
        # Use strong L2 regularization (C=0.01) to eliminate Gambler's Fallacy inversion on streak/omission features
        self._tabular_clf = LogisticRegression(C=0.01, max_iter=500, random_state=self.random_state)
        self._has_sequence_tables = False
        self._classes = np.array([0, 1], dtype=np.int64)

    def _build_tables(
        self,
        digits: np.ndarray,
        params: MarkovHyperParams,
        contiguous_step: Optional[np.ndarray] = None,
    ) -> tuple[list[dict[tuple[int, ...], np.ndarray]], list[dict[tuple[int, ...], np.ndarray]], np.ndarray, np.ndarray]:
        n = len(digits)
        K = params.max_order
        digit_tables: list[dict[tuple[int, ...], np.ndarray]] = [{} for _ in range(K + 1)]
        bs_tables: list[dict[tuple[int, ...], np.ndarray]] = [{} for _ in range(K + 1)]
        digit_marg = np.zeros(10, dtype=np.float64)
        bs_marg = np.zeros(2, dtype=np.float64)
        if n == 0:
            return digit_tables, bs_tables, np.full(10, 0.1), np.full(2, 0.5)

        bs_seq = (digits >= 5).astype(np.int64)
        hl = max(25.0, float(params.decay_halflife))
        ln2 = math.log(2.0)

        for idx in range(n):
            d = int(digits[idx])
            if not (0 <= d <= 9):
                continue
            age = (n - 1) - idx
            w = math.exp(-ln2 * age / hl)
            b = int(bs_seq[idx])
            digit_marg[d] += w
            bs_marg[b] += w

            for order in range(1, K + 1):
                if idx < order:
                    continue
                if contiguous_step is not None and not bool(np.all(contiguous_step[idx - order + 1 : idx + 1])):
                    continue
                d_ctx = tuple(int(v) for v in digits[idx - order : idx])
                b_ctx = tuple(int(v) for v in bs_seq[idx - order : idx])

                d_arr = digit_tables[order].get(d_ctx)
                if d_arr is None:
                    d_arr = np.zeros(10, dtype=np.float64)
                    digit_tables[order][d_ctx] = d_arr
                d_arr[d] += w

                b_arr = bs_tables[order].get(b_ctx)
                if b_arr is None:
                    b_arr = np.zeros(2, dtype=np.float64)
                    bs_tables[order][b_ctx] = b_arr
                b_arr[b] += w

        d_tot = float(digit_marg.sum())
        digit_marg_p = (digit_marg + params.alpha) / max(1e-12, d_tot + 10.0 * params.alpha)
        b_tot = float(bs_marg.sum())
        bs_marg_p = (bs_marg + params.alpha) / max(1e-12, b_tot + 2.0 * params.alpha)
        return digit_tables, bs_tables, digit_marg_p, bs_marg_p

    @staticmethod
    def _predict_single_from_tables(
        tail_digits: Sequence[int],
        params: MarkovHyperParams,
        digit_tables: list[dict[tuple[int, ...], np.ndarray]],
        bs_tables: list[dict[tuple[int, ...], np.ndarray]],
        digit_marg: np.ndarray,
        bs_marg: np.ndarray,
    ) -> tuple[np.ndarray, float, dict[str, Any]]:
        """Predict 10-digit posterior & Big probability with reliability-weighted variable order."""
        K = min(params.max_order, len(tail_digits))
        d_log = np.log(np.clip(digit_marg, 1e-8, 1.0))
        bs_log = np.log(np.clip(bs_marg, 1e-8, 1.0))

        order_weights_sum_d = 1.0
        order_weights_sum_b = 1.0
        d_accum = d_log.copy()
        b_accum = bs_log.copy()

        tail_list = [int(v) for v in tail_digits]
        bs_tail = [1 if v >= 5 else 0 for v in tail_list]
        effective_order = 0
        matched_n_obs = 0.0
        order_breakdown: dict[int, float] = {}

        for order in range(1, K + 1):
            d_ctx = tuple(tail_list[-order:])
            b_ctx = tuple(bs_tail[-order:])
            d_counts = digit_tables[order].get(d_ctx)
            b_counts = bs_tables[order].get(b_ctx)

            # Weight each order by specificity (k^p) times effective sample evidence n/(n+c)
            if d_counts is not None:
                n_d = float(d_counts.sum())
                if n_d > 0.0:
                    eff_w = (order ** params.order_power) * (n_d / (n_d + 8.0 * params.alpha))
                    p_k = (d_counts + params.alpha * digit_marg * 10.0) / (n_d + 10.0 * params.alpha)
                    d_accum += eff_w * np.log(np.clip(p_k, 1e-8, 1.0))
                    order_weights_sum_d += eff_w
                    effective_order = max(effective_order, order)
                    matched_n_obs = max(matched_n_obs, n_d)
                    order_breakdown[order] = round(n_d, 2)

            if b_counts is not None:
                n_b = float(b_counts.sum())
                if n_b > 0.0:
                    eff_wb = (order ** params.order_power) * (n_b / (n_b + 6.0 * params.alpha))
                    p_bk = (b_counts + params.alpha * bs_marg * 2.0) / (n_b + 2.0 * params.alpha)
                    b_accum += eff_wb * np.log(np.clip(p_bk, 1e-8, 1.0))
                    order_weights_sum_b += eff_wb
                    matched_n_obs = max(matched_n_obs, n_b)

        digit_probs = _softmax(d_accum / max(1e-9, order_weights_sum_d), temperature=params.temperature)
        bs_probs = _softmax(b_accum / max(1e-9, order_weights_sum_b), temperature=params.temperature)

        # Blend direct Big/Small Markov posterior with digit-sum Big probability (consistency-preserving)
        digit_bs_big = float(digit_probs[5:10].sum())
        p_big = float(np.clip(0.55 * float(bs_probs[1]) + 0.45 * digit_bs_big, 1e-4, 1.0 - 1e-4))
        # Rescale small/big digit blocks smoothly so p(digits>=5) equals p_big
        if digit_probs[5:10].sum() > 1e-9 and digit_probs[0:5].sum() > 1e-9:
            digit_probs = digit_probs.copy()
            digit_probs[5:10] *= p_big / float(digit_probs[5:10].sum())
            digit_probs[0:5] *= (1.0 - p_big) / float(digit_probs[0:5].sum())
            digit_probs /= float(digit_probs.sum())

        meta = {
            "effective_order": effective_order,
            "context_n_obs": round(matched_n_obs, 2),
            "order_support": order_breakdown,
        }
        return digit_probs, p_big, meta

    def fit_sequence(
        self,
        digits: Sequence[int],
        *,
        contiguous_step: Optional[Sequence[bool]] = None,
        optimize_constants: Optional[bool] = None,
    ) -> "MultiParamMarkovModel":
        """Fit variable-order Markov constants & transition tables cleanly on causal history."""
        arr = np.asarray([int(d) for d in digits if 0 <= int(d) <= 9], dtype=np.int64)
        self._digit_history = arr.tolist()
        contig = np.asarray(contiguous_step, dtype=bool) if contiguous_step is not None and len(contiguous_step) == len(arr) else None

        should_opt = self.calibrate_constants if optimize_constants is None else bool(optimize_constants)
        chosen = self.params
        best_score = float("inf")
        evaluated = 0

        if should_opt and len(arr) >= 120:
            # Causal walk-forward validation on the last min(240, 25%) draws using only prior context
            val_len = min(240, max(40, len(arr) // 5))
            split = len(arr) - val_len
            train_sub = arr[:split]
            contig_sub = contig[:split] if contig is not None else None
            cand_alphas = (0.6, 1.25, 3.0, 6.0)
            cand_halflives = (200, 600, 1800) if len(arr) > 500 else (self.params.decay_halflife,)
            cand_temps = (0.85, 1.0, 1.35)

            for alpha in cand_alphas:
                for hl in cand_halflives:
                    trial_base = MarkovHyperParams(
                        max_order=self.params.max_order,
                        alpha=alpha,
                        decay_halflife=hl,
                        temperature=1.0,
                        order_power=self.params.order_power,
                    )
                    dt, bt, dm, bm = self._build_tables(train_sub, trial_base, contiguous_step=contig_sub)
                    for temp in cand_temps:
                        evaluated += 1
                        trial_p = MarkovHyperParams(
                            max_order=self.params.max_order,
                            alpha=alpha,
                            decay_halflife=hl,
                            temperature=temp,
                            order_power=self.params.order_power,
                        )
                        nll = 0.0
                        for idx in range(split, len(arr)):
                            _, p_big, _ = self._predict_single_from_tables(
                                arr[max(0, idx - trial_p.max_order) : idx],
                                trial_p,
                                dt,
                                bt,
                                dm,
                                bm,
                            )
                            y_true = 1 if arr[idx] >= 5 else 0
                            prob = p_big if y_true == 1 else (1.0 - p_big)
                            nll -= math.log(max(1e-6, min(1.0 - 1e-6, prob)))
                        mean_nll = nll / max(1, val_len)
                        if mean_nll < best_score:
                            best_score = mean_nll
                            chosen = trial_p

        self.params = chosen
        dt, bt, dm, bm = self._build_tables(arr, self.params, contiguous_step=contig)
        self._digit_tables = dt
        self._bs_tables = bt
        self._digit_marginal = dm
        self._bs_marginal = bm
        self._has_sequence_tables = len(arr) > 0
        self._calibration_report = {
            "n_draws": int(len(arr)),
            "evaluated_constant_sets": evaluated,
            "best_val_log_loss": round(best_score, 5) if evaluated > 0 and math.isfinite(best_score) else None,
            "max_order": self.params.max_order,
            "alpha": self.params.alpha,
            "decay_halflife": self.params.decay_halflife,
            "temperature": self.params.temperature,
            "unique_order_contexts": [len(tbl) for tbl in self._digit_tables[1:]],
        }
        return self

    def partial_update(self, new_digits: Sequence[int]) -> "MultiParamMarkovModel":
        """Incrementally incorporate new live draws and refresh transition constants."""
        clean_new = [int(d) for d in new_digits if 0 <= int(d) <= 9]
        if not clean_new:
            return self
        self._digit_history.extend(clean_new)
        if len(self._digit_history) > 50_000:
            self._digit_history = self._digit_history[-50_000:]
        return self.fit_sequence(self._digit_history, optimize_constants=False)

    def predict_horizon(
        self,
        history_digits: Optional[Sequence[int]] = None,
        steps: int = 5,
    ) -> list[dict[str, Any]]:
        """Forecast horizons +1..+steps using exact distribution propagation over contexts."""
        if not self._has_sequence_tables:
            uniform = np.full(10, 0.1, dtype=np.float64)
            return [
                {
                    "step": h,
                    "digit_probs": uniform.copy(),
                    "big_prob": 0.5,
                    "small_prob": 0.5,
                    "red_prob": 0.5,
                    "green_prob": 0.5,
                    "violet_prob": 0.2,
                    "predicted_digit": 5,
                    "predicted_size": "Big",
                    "predicted_color": "green",
                    "context_n_obs": 0.0,
                    "effective_order": 0,
                    "constants": self._calibration_report,
                }
                for h in range(1, max(1, int(steps)) + 1)
            ]

        tail = list(int(v) for v in (history_digits if history_digits is not None else self._digit_history))
        tail = tail[-max(16, self.params.max_order + 2) :]
        out: list[dict[str, Any]] = []

        # Step +1 exact conditioning; steps +2..+K propagate mixture of top-probable states + transition matrix
        # Build 10x10 1st-order transition operator weighted towards stationary equilibrium for multi-step roll
        T = np.zeros((10, 10), dtype=np.float64)
        for d_prev in range(10):
            cnt = self._digit_tables[1].get((d_prev,)) if len(self._digit_tables) > 1 else None
            if cnt is not None and float(cnt.sum()) > 0:
                T[d_prev] = (cnt + self.params.alpha * self._digit_marginal * 10.0) / (
                    float(cnt.sum()) + 10.0 * self.params.alpha
                )
            else:
                T[d_prev] = self._digit_marginal.copy()

        d_probs_1, p_big_1, meta_1 = self._predict_single_from_tables(
            tail,
            self.params,
            self._digit_tables,
            self._bs_tables,
            self._digit_marginal,
            self._bs_marginal,
        )
        cur_d = d_probs_1.copy()

        for h in range(1, max(1, int(steps)) + 1):
            if h == 1:
                step_d = d_probs_1
                step_big = p_big_1
                step_meta = meta_1
            else:
                # Chapman-Kolmogorov transition step + mild damping toward calibrated marginal
                cur_d = cur_d @ T
                damp = min(0.65, 0.15 * (h - 1))
                step_d = (1.0 - damp) * cur_d + damp * self._digit_marginal
                step_d /= max(1e-12, float(step_d.sum()))
                step_big = float(step_d[5:10].sum())
                step_meta = {
                    "effective_order": max(1, meta_1.get("effective_order", 1) - (h - 1)),
                    "context_n_obs": meta_1.get("context_n_obs", 0.0),
                    "order_support": meta_1.get("order_support", {}),
                }

            derived = _digit_probs_to_derived(step_d)
            best_digit = int(np.argmax(step_d))
            best_size = "Big" if derived["big"] >= derived["small"] else "Small"
            # Primary color is red vs green; note violet co-occurs with 0 and 5
            best_color = "red" if derived["red"] >= derived["green"] else "green"
            if derived["violet"] >= max(derived["red"], derived["green"]) * 0.85:
                best_color = f"{best_color}|violet"

            out.append(
                {
                    "step": h,
                    "digit_probs": step_d.copy(),
                    "big_prob": float(step_big),
                    "small_prob": float(1.0 - step_big),
                    "red_prob": float(derived["red"]),
                    "green_prob": float(derived["green"]),
                    "violet_prob": float(derived["violet"]),
                    "predicted_digit": best_digit,
                    "predicted_size": best_size,
                    "predicted_color": best_color,
                    "context_n_obs": float(step_meta.get("context_n_obs", 0.0)),
                    "effective_order": int(step_meta.get("effective_order", 0)),
                    "constants": dict(self._calibration_report),
                }
            )
        return out

    # ------------------------------------------------------------------
    # scikit-learn / MODEL_CATALOG Unified Wrapper Compatibility
    # ------------------------------------------------------------------

    def fit(self, X: Any, y: Any, X_seq: Optional[np.ndarray] = None) -> "MultiParamMarkovModel":
        X_np = np.asarray(X, dtype=np.float64)
        y_np = np.asarray(y, dtype=np.int64).ravel()
        X_np = np.nan_to_num(X_np, nan=0.0, posinf=0.0, neginf=0.0)

        if X_seq is not None and X_seq.ndim == 3 and X_seq.shape[2] >= 10:
            # Channel 0..9 in build_causal_sequence_windows holds one-hot encoded lag digits!
            digits_from_seq: list[int] = []
            seq_np = np.asarray(X_seq, dtype=np.float32)
            # Reconstruct contiguous tail digits from the lag-1 slot (-1 timestep) of each sample
            for row in seq_np:
                hot = row[-1, :10]
                if float(np.sum(hot)) > 0.5:
                    digits_from_seq.append(int(np.argmax(hot)))
            if len(digits_from_seq) >= 32:
                self.fit_sequence(digits_from_seq, optimize_constants=self.calibrate_constants)

        X_scaled = self._scaler.fit_transform(X_np)
        if len(np.unique(y_np)) >= 2:
            self._tabular_clf.fit(X_scaled, y_np)
        else:
            # Degenerate single-class safety
            self._classes = np.array([0, 1], dtype=np.int64)
        return self

    def predict_proba(self, X: Any, X_seq: Optional[np.ndarray] = None) -> np.ndarray:
        X_np = np.asarray(X, dtype=np.float64)
        X_np = np.nan_to_num(X_np, nan=0.0, posinf=0.0, neginf=0.0)
        try:
            X_scaled = self._scaler.transform(X_np)
            tab_probs = self._tabular_clf.predict_proba(X_scaled)
            if tab_probs.shape[1] == 2:
                p_tab = tab_probs[:, 1]
            else:
                p_tab = np.full(len(X_np), 0.5)
        except Exception:
            p_tab = np.full(len(X_np), 0.5)

        if self._has_sequence_tables and X_seq is not None and X_seq.ndim == 3 and X_seq.shape[2] >= 10:
            p_markov = np.empty(len(X_seq), dtype=np.float64)
            seq_np = np.asarray(X_seq, dtype=np.float32)
            for idx, win in enumerate(seq_np):
                tail = [int(np.argmax(step[:10])) for step in win[-self.params.max_order :] if float(np.sum(step[:10])) > 0.5]
                _, p_b, _ = self._predict_single_from_tables(
                    tail,
                    self.params,
                    self._digit_tables,
                    self._bs_tables,
                    self._digit_marginal,
                    self._bs_marginal,
                )
                p_markov[idx] = p_b
            blended = np.clip(0.75 * p_markov[: len(X_np)] + 0.25 * p_tab, 1e-4, 1.0 - 1e-4)
        elif self._has_sequence_tables and len(self._digit_history) >= 1:
            # Reconstruct sequence Markov probability directly from sequence history if X_seq was omitted
            tail = self._digit_history[-self.params.max_order :]
            _, p_b, _ = self._predict_single_from_tables(
                tail,
                self.params,
                self._digit_tables,
                self._bs_tables,
                self._digit_marginal,
                self._bs_marginal,
            )
            blended = np.clip(0.75 * p_b + 0.25 * p_tab, 1e-4, 1.0 - 1e-4)
        else:
            blended = np.clip(p_tab, 1e-4, 1.0 - 1e-4)

        return np.column_stack([1.0 - blended, blended])

    def predict(self, X: Any, X_seq: Optional[np.ndarray] = None) -> np.ndarray:
        return (self.predict_proba(X, X_seq=X_seq)[:, 1] >= 0.5).astype(np.int64)

    def get_diagnostics(self) -> dict[str, Any]:
        return {
            "family": "markov_multi_param",
            "params": {
                "max_order": self.params.max_order,
                "alpha": self.params.alpha,
                "decay_halflife": self.params.decay_halflife,
                "temperature": self.params.temperature,
                "order_power": self.params.order_power,
            },
            "calibration": dict(self._calibration_report),
            "digit_marginal": [round(float(v), 5) for v in self._digit_marginal],
            "bs_marginal": [round(float(v), 5) for v in self._bs_marginal],
        }
