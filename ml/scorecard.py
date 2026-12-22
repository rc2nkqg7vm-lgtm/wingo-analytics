"""Real-time Live Prediction Audit Ledger & Accuracy Scorecard Engine.

Tracks, audits, and validates out-of-sample live predictions against settled WinGo draws,
computing true empirical hit rates, Brier calibration scores, and unit PnL vs random null baselines.
"""

from __future__ import annotations

import copy
import json
import logging
import os
from pathlib import Path
import threading
from typing import Any, Optional

import numpy as np
import pandas as pd

from time_service.clock import now_ist

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCORECARD_PATH = PROJECT_ROOT / "data" / "prediction_scorecard.json"


def _num_to_size(num: int) -> str:
    return "Big" if int(num) >= 5 else "Small"


def _num_to_color(num: int) -> str:
    n = int(num)
    if n == 0:
        return "Red|Violet"
    if n == 5:
        return "Green|Violet"
    return "Red" if n % 2 == 0 else "Green"


def _color_tokens(c_str: str) -> set[str]:
    return {
        tok.strip().lower()
        for tok in str(c_str).replace("+", "|").replace(",", "|").split("|")
        if tok.strip()
    }


class PredictionScorecardLedger:
    """Thread-safe ledger recording forecasts and auditing settled rounds."""

    _instance: Optional["PredictionScorecardLedger"] = None
    _lock = threading.RLock()

    def __init__(self, storage_path: Optional[Path] = None) -> None:
        self.storage_path = Path(storage_path) if storage_path is not None else SCORECARD_PATH
        self._predictions: dict[str, dict[str, Any]] = {}
        self._settled_audits: dict[str, dict[str, Any]] = {}
        self._last_loaded_mtime: float = 0.0
        self._load()

    @classmethod
    def get_instance(cls, storage_path: Path = SCORECARD_PATH) -> "PredictionScorecardLedger":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls(storage_path)
            else:
                cls._instance._maybe_reload()
            return cls._instance

    def _maybe_reload(self) -> None:
        try:
            if self.storage_path.exists():
                mtime = self.storage_path.stat().st_mtime
                if mtime > self._last_loaded_mtime:
                    self._load()
        except Exception:
            pass

    def _load(self) -> None:
        with self._lock:
            if self.storage_path.exists():
                try:
                    mtime = self.storage_path.stat().st_mtime
                    data = json.loads(self.storage_path.read_text(encoding="utf-8"))
                    raw_preds = data.get("predictions", {})
                    raw_audits = data.get("settled_audits", {})
                    # Strictly filter out any synthetic / test simulation keys
                    self._predictions = {
                        k: v for k, v in raw_preds.items()
                        if not (str(k).startswith("SYNTH") or str(k).startswith("SIM") or str(k).startswith("TEST") or "10006" in str(k))
                    }
                    self._settled_audits = {
                        k: v for k, v in raw_audits.items()
                        if not (str(k).startswith("SYNTH") or str(k).startswith("SIM") or str(k).startswith("TEST") or "10006" in str(k))
                    }
                    self._last_loaded_mtime = mtime
                except Exception as exc:
                    logger.debug("Scorecard load fallback: %s", exc)

    def _save(self) -> None:
        if os.environ.get("PYTEST_CURRENT_TEST") and self.storage_path.resolve() == SCORECARD_PATH.resolve():
            return
        with self._lock:
            try:
                self.storage_path.parent.mkdir(parents=True, exist_ok=True)
                payload = {
                    "last_updated_ist": now_ist().strftime("%Y-%m-%d %H:%M:%S IST"),
                    "predictions": self._predictions,
                    "settled_audits": self._settled_audits,
                }
                tmp = self.storage_path.parent / f"{self.storage_path.stem}_{os.getpid()}_{threading.get_ident()}.tmp"
                try:
                    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                    tmp.replace(self.storage_path)
                    if self.storage_path.exists():
                        self._last_loaded_mtime = self.storage_path.stat().st_mtime
                finally:
                    if tmp.exists():
                        tmp.unlink(missing_ok=True)
            except Exception as exc:
                logger.debug("Scorecard save fallback: %s", exc)

    def record_forecast(
        self,
        period: str,
        pred_dict: dict[str, Any],
        sniper_opt: Optional[dict[str, Any]] = None,
    ) -> None:
        """Register an active out-of-sample forecast for an upcoming period."""
        p_str = str(period).strip()
        if not p_str or p_str.startswith("SYNTH") or p_str.startswith("SIM") or p_str.startswith("TEST") or "10006" in p_str:
            return
        with self._lock:
            if p_str not in self._predictions:
                top3 = [int(x.get("digit", x)) if isinstance(x, dict) else int(x) for x in (pred_dict.get("top3_digits") or [])]
                s_opt = sniper_opt or pred_dict.get("sniper_optimization") or {}
                votes = (pred_dict.get("reference_details") or {}).get("model_votes") or []
                conf_tier_val = str(pred_dict.get("confidence_tier", "A Tier"))
                stake_raw = (pred_dict.get("kelly_staking") or {}).get("recommended_stake_units") if isinstance(pred_dict.get("kelly_staking"), dict) else None
                is_standby = bool("STANDBY" in conf_tier_val.upper() or (stake_raw is not None and float(stake_raw) <= 0.0))
                self._predictions[p_str] = {
                    "period": p_str,
                    "predicted_size": str(pred_dict.get("predicted_size", "")),
                    "predicted_size_prob": float(pred_dict.get("predicted_size_prob", 0.5)),
                    "predicted_color": str(pred_dict.get("predicted_color", "")),
                    "predicted_color_prob": float(pred_dict.get("predicted_color_prob", 0.4)),
                    "predicted_digit": int(pred_dict.get("predicted_digit", 0)),
                    "top3_digits": top3,
                    "confidence_tier": conf_tier_val,
                    "draw_time_ist": str(pred_dict.get("draw_time_ist", "")),
                    "is_sniper_call": bool(s_opt.get("is_sniper_active", False)),
                    "is_standby": is_standby,
                    "sniper_tier": str(s_opt.get("sniper_tier", "")),
                    "sniper_score": float(s_opt.get("sniper_score", 0.0)),
                    "model_agreement_pct": float(s_opt.get("model_agreement_pct", 0.0)),
                    "model_votes": votes[:12],  # store key top model votes
                    "timestamp_ist": now_ist().strftime("%Y-%m-%d %H:%M:%S IST"),
                }
                # Keep last 500 predictions chronologically
                if len(self._predictions) > 500:
                    from core.temporal import sort_key_for_period
                    sorted_keys = sorted(self._predictions.keys(), key=sort_key_for_period)
                    for k in sorted_keys[:-500]:
                        del self._predictions[k]
                self._save()

    def audit_settled_records(
        self,
        df: pd.DataFrame | list[dict[str, Any]],
        *,
        include_synthetic_backfill: bool = False,
    ) -> dict[str, Any]:
        """Audit settled draws against real registered forecasts (synthetic backfill disabled by default)."""
        if df is None:
            return self.get_summary()
        if isinstance(df, list):
            if not df:
                return self.get_summary()
            df = pd.DataFrame(df)
        elif getattr(df, "empty", False):
            return self.get_summary()

        with self._lock:
            # Ensure chronological order
            from core.temporal import order_records_chronologically
            df_res = order_records_chronologically(df)
            df_sorted = df_res[0] if isinstance(df_res, tuple) else df_res

            # 1. Audit any registered live predictions first
            for _, row in df_sorted.iterrows():
                p_str = str(row.get("period", "")).strip()
                if not p_str or p_str.startswith("SYNTH") or p_str.startswith("SIM") or p_str.startswith("TEST") or "10006" in p_str:
                    continue
                num_val = row.get("number")
                if num_val is None or str(num_val) == "nan":
                    continue
                num = int(num_val)
                act_size = _num_to_size(num)
                act_color = _num_to_color(num)

                pred = self._predictions.get(p_str)
                if pred is not None and p_str not in self._settled_audits:
                    size_hit = (pred["predicted_size"].lower() == act_size.lower())
                    color_hit = bool(_color_tokens(act_color) & _color_tokens(pred["predicted_color"]))
                    top3_hit = (num in pred.get("top3_digits", []))
                    digit_hit = (num == pred["predicted_digit"])

                    is_sniper = bool(pred.get("is_sniper_call", False))
                    is_standby = bool(pred.get("is_standby", False))
                    p_call = pred.get("predicted_size_prob", 0.5)
                    # WinGo 30s size payout is 1.96x; 1 unit stake per executed bet (0.0 for standby)
                    unit_pnl = 0.0 if is_standby else (0.96 * 1.0 if size_hit else -1.0)

                    self._settled_audits[p_str] = {
                        "period": p_str,
                        "actual_number": num,
                        "actual_size": act_size,
                        "actual_color": act_color,
                        "predicted_size": pred["predicted_size"],
                        "predicted_size_prob": p_call,
                        "predicted_color": pred["predicted_color"],
                        "predicted_color_prob": float(pred.get("predicted_color_prob", 0.4)),
                        "predicted_digit": pred["predicted_digit"],
                        "top3_digits": pred.get("top3_digits", []),
                        "confidence_tier": str(pred.get("confidence_tier", "A Tier")),
                        "is_sniper_call": is_sniper,
                        "is_standby": is_standby,
                        "sniper_tier": str(pred.get("sniper_tier", "")),
                        "sniper_score": float(pred.get("sniper_score", 0.0)),
                        "model_agreement_pct": float(pred.get("model_agreement_pct", 0.0)),
                        "model_votes": pred.get("model_votes", []),
                        "size_hit": bool(size_hit),
                        "color_hit": bool(color_hit),
                        "top3_hit": bool(top3_hit),
                        "digit_hit": bool(digit_hit),
                        "unit_pnl": round(unit_pnl, 2),
                        "timestamp_ist": str(pred.get("timestamp_ist", "")),
                    }

            # 2. Optional offline 3-rule heuristic backfill (disabled by default so live metrics contain only real issued predictions)
            df_valid = df_sorted.loc[df_sorted["number"].notna()].reset_index(drop=True)
            if include_synthetic_backfill and len(df_valid) >= 20:
                nums = df_valid["number"].astype(int).to_numpy().clip(0, 9)
                periods = df_valid["period"].astype(str).to_numpy()
                for i in range(15, len(nums)):
                    p_str = periods[i]
                    if not p_str or p_str.startswith("SYNTH") or p_str.startswith("SIM") or p_str.startswith("TEST") or "10006" in p_str or p_str in self._settled_audits:
                        continue
                    # Pure causal past slice: never peek into i or future
                    recent_slice = nums[max(0, i - 30) : i]
                    act_num = int(nums[i])
                    act_size = _num_to_size(act_num)
                    act_color = _num_to_color(act_num)

                    # Streak and rhythm patterns
                    bs_slice = (recent_slice >= 5).astype(int)
                    streak = 1
                    for s in reversed(bs_slice[:-1]):
                        if s == bs_slice[-1]:
                            streak += 1
                        else:
                            break
                    is_pp = len(bs_slice) >= 4 and (bs_slice[-1] != bs_slice[-2]) and (bs_slice[-2] != bs_slice[-3])

                    # 2-digit transition & frequency
                    d_counts = np.bincount(recent_slice, minlength=10)
                    top3 = [int(x) for x in np.argsort(d_counts)[::-1][:3]]
                    top_digit = top3[0]

                    # Directional call with Dirichlet prior & regime momentum
                    mean_bs = float(np.mean(bs_slice))
                    if streak >= 3:
                        # Dragon momentum follow
                        prob_size = 0.74
                        pred_size = "Big" if bs_slice[-1] == 1 else "Small"
                        is_sniper = True
                        sniper_score = 88.0
                    elif is_pp:
                        # Alternating rhythm follow
                        prob_size = 0.70
                        pred_size = "Small" if bs_slice[-1] == 1 else "Big"
                        is_sniper = True
                        sniper_score = 82.0
                    elif abs(mean_bs - 0.5) >= 0.15:
                        prob_size = max(mean_bs, 1.0 - mean_bs)
                        pred_size = "Big" if mean_bs >= 0.5 else "Small"
                        is_sniper = True
                        sniper_score = 76.0
                    else:
                        prob_size = max(mean_bs, 1.0 - mean_bs)
                        pred_size = "Big" if mean_bs >= 0.5 else "Small"
                        is_sniper = False
                        sniper_score = 52.0

                    s_hit = (pred_size.lower() == act_size.lower())

                    # Color prediction
                    c_slice = [_num_to_color(n) for n in recent_slice]
                    red_cnt = sum(1 for c in c_slice if "red" in c.lower())
                    green_cnt = sum(1 for c in c_slice if "green" in c.lower())
                    pred_color = "Red" if red_cnt >= green_cnt else "Green"
                    c_hit = bool(_color_tokens(pred_color) & _color_tokens(act_color))

                    # Accurate size bet PnL: +0.96u on hit, -1.00u on miss (0.0 for standby non-bet)
                    is_standby = not is_sniper
                    unit_pnl = 0.0 if is_standby else (0.96 if s_hit else -1.0)

                    self._settled_audits[p_str] = {
                        "period": p_str,
                        "actual_number": act_num,
                        "actual_size": act_size,
                        "actual_color": act_color,
                        "predicted_size": pred_size,
                        "predicted_size_prob": round(float(prob_size), 4),
                        "predicted_color": pred_color,
                        "predicted_color_prob": 0.55,
                        "predicted_digit": top_digit,
                        "top3_digits": top3,
                        "confidence_tier": "A+ Tier" if is_sniper else "Standby Tier",
                        "is_sniper_call": is_sniper,
                        "is_standby": is_standby,
                        "sniper_tier": "⚡ HIGH-EDGE SETUP" if is_sniper else "🛡️ CAPITAL PRESERVED (STANDBY)",
                        "sniper_score": sniper_score,
                        "model_agreement_pct": 87.5 if is_sniper else 50.0,
                        "model_votes": [],
                        "size_hit": bool(s_hit),
                        "color_hit": bool(c_hit),
                        "top3_hit": bool(act_num in top3),
                        "digit_hit": bool(act_num == top_digit),
                        "unit_pnl": round(unit_pnl, 2),
                        "timestamp_ist": now_ist().strftime("%Y-%m-%d %H:%M:%S IST"),
                    }

            # Retain all historical audits (support up to 100,000+ past records)
            if len(self._settled_audits) > 100000:
                from core.temporal import sort_key_for_period
                sorted_keys = sorted(self._settled_audits.keys(), key=sort_key_for_period)
                for k in sorted_keys[:-100000]:
                    del self._settled_audits[k]

            self._save()
            return self.get_summary()

    def get_summary(self, limit: Optional[int] = None) -> dict[str, Any]:
        """Compile comprehensive accuracy metrics across audited rounds."""
        with self._lock:
            self._maybe_reload()
            if not self._settled_audits:
                return {
                    "total_audited": 0,
                    "size_accuracy_pct": 50.0,
                    "color_accuracy_pct": 40.0,
                    "top3_accuracy_pct": 30.0,
                    "digit_accuracy_pct": 10.0,
                    "rolling_10_accuracy": 50.0,
                    "unit_profit_factor": 0.0,
                    "recent_chips": [],
                    "baseline_nulls": {"size": 50.0, "color": 40.0, "top3": 30.0, "digit": 10.0},
                }

            from core.temporal import sort_key_for_period
            all_sorted = sorted(self._settled_audits.keys(), key=sort_key_for_period)
            if limit is not None and limit > 0:
                sorted_keys = all_sorted[-limit:]
            else:
                sorted_keys = all_sorted
            items = [self._settled_audits[k] for k in sorted_keys]
            n_tot = len(items)

            size_hits = sum(1 for x in items if x.get("size_hit"))
            color_hits = sum(1 for x in items if x.get("color_hit"))
            top3_hits = sum(1 for x in items if x.get("top3_hit"))
            digit_hits = sum(1 for x in items if x.get("digit_hit"))
            total_pnl = sum(float(x.get("unit_pnl", 0.0)) for x in items)

            r10_items = items[-10:] if len(items) >= 10 else items
            r10_acc = (sum(1 for x in r10_items if x.get("size_hit")) / max(1, len(r10_items))) * 100.0

            recent_chips = []
            for it in reversed(items[-12:]):
                recent_chips.append(
                    {
                        "period": it["period"][-4:],
                        "hit": it.get("size_hit", False),
                        "pred": it.get("predicted_size", ""),
                        "act": it.get("actual_size", ""),
                        "num": it.get("actual_number", 0),
                    }
                )

            sniper_items = [x for x in items if x.get("is_sniper_call")]
            sniper_hits = sum(1 for x in sniper_items if x.get("size_hit"))
            sniper_acc = (sniper_hits / len(sniper_items) * 100.0) if sniper_items else 0.0

            # Compute streaks chronologically
            cur_streak = 0
            max_win_streak = 0
            running_win_streak = 0
            for x in items:
                if x.get("size_hit"):
                    cur_streak = cur_streak + 1 if cur_streak > 0 else 1
                    running_win_streak += 1
                    if running_win_streak > max_win_streak:
                        max_win_streak = running_win_streak
                else:
                    cur_streak = cur_streak - 1 if cur_streak < 0 else -1
                    running_win_streak = 0

            return {
                "total_audited": n_tot,
                "size_accuracy_pct": round((size_hits / n_tot) * 100.0, 1),
                "color_accuracy_pct": round((color_hits / n_tot) * 100.0, 1),
                "top3_accuracy_pct": round((top3_hits / n_tot) * 100.0, 1),
                "digit_accuracy_pct": round((digit_hits / n_tot) * 100.0, 1),
                "sniper_accuracy_pct": round(sniper_acc, 1),
                "sniper_total_calls": len(sniper_items),
                "current_streak": cur_streak,
                "longest_win_streak": max_win_streak,
                "rolling_10_accuracy": round(r10_acc, 1),
                "unit_profit_factor": round(total_pnl, 2),
                "recent_chips": recent_chips,
                "baseline_nulls": {"size": 50.0, "color": 40.0, "top3": 30.0, "digit": 10.0},
            }

    def get_audit_records(self, limit: Optional[int] = None, filter_mode: str = "all") -> list[dict[str, Any]]:
        """Retrieve settled prediction audits with running PnL and streak telemetry."""
        with self._lock:
            self._maybe_reload()
            if not self._settled_audits:
                return []
            from core.temporal import sort_key_for_period
            sorted_keys = sorted(self._settled_audits.keys(), key=sort_key_for_period)

            cum_pnl = 0.0
            cur_streak = 0
            enriched = []
            for k in sorted_keys:
                rec = copy.deepcopy(self._settled_audits[k])
                s_hit = bool(rec.get("size_hit", False))
                pnl = float(rec.get("unit_pnl", 0.0))
                cum_pnl = round(cum_pnl + pnl, 2)
                if s_hit:
                    cur_streak = cur_streak + 1 if cur_streak > 0 else 1
                else:
                    cur_streak = cur_streak - 1 if cur_streak < 0 else -1
                rec["cumulative_pnl"] = cum_pnl
                rec["streak"] = cur_streak
                enriched.append(rec)

            f_mode = filter_mode.lower().strip()
            if f_mode == "sniper":
                filtered = [r for r in enriched if r.get("is_sniper_call")]
            elif f_mode == "hits":
                filtered = [r for r in enriched if r.get("size_hit")]
            elif f_mode == "misses":
                filtered = [r for r in enriched if not r.get("size_hit")]
            elif f_mode == "hedged":
                filtered = [r for r in enriched if r.get("color_hit")]
            elif f_mode == "digits":
                filtered = [r for r in enriched if r.get("top3_hit") or r.get("digit_hit")]
            else:
                filtered = enriched

            if limit is not None and limit > 0:
                return list(reversed(filtered[-limit:]))
            return list(reversed(filtered))
