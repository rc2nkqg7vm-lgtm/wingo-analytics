"""Champion vs Challenger Statistical Comparison, Promotion Gate, and Rollback."""

from __future__ import annotations

from typing import Any, Optional

from mlops.registry import ModelRegistry


class ChampionChallengerManager:
    """Enforces objective non-actionable criteria before promoting a Challenger over Champion."""

    def __init__(self, registry: Optional[ModelRegistry] = None) -> None:
        self.registry = registry or ModelRegistry()

    def evaluate_challenger(
        self,
        *,
        champion_metrics: Optional[dict[str, Any]],
        challenger_metrics: dict[str, Any],
        min_eval_n: int = 30,
        min_brier_improvement: float = 0.002,
    ) -> dict[str, Any]:
        """Compare Challenger vs Champion strictly on OOS Brier, ECE, LogLoss, and Validation Gate."""
        gate = str(challenger_metrics.get("validation_status", "REJECTED")).upper()
        n = int(challenger_metrics.get("n") or challenger_metrics.get("eval_n") or 0)
        brier_ch = float(challenger_metrics.get("brier", 1.0))
        ece_ch = float(challenger_metrics.get("ece", 1.0))

        if gate != "PASSED" or n < min_eval_n or ece_ch > 0.15:
            return {
                "promote": False,
                "reason": (
                    f"Challenger failed validation gate ({challenger_metrics.get('validation_reason') or 'ECE/N gate'})"
                ),
            }

        if champion_metrics is None:
            return {
                "promote": True,
                "reason": "No prior Champion exists; validated Challenger qualifies as initial Champion.",
            }

        brier_champ = float(champion_metrics.get("brier", 1.0))
        ece_champ = float(champion_metrics.get("ece", 1.0))
        delta_brier = brier_champ - brier_ch

        if delta_brier >= min_brier_improvement and ece_ch <= ece_champ + 0.02:
            return {
                "promote": True,
                "reason": f"Challenger reduced Brier by {delta_brier:.4f} while keeping ECE={ece_ch:.4f}<=champ+0.02",
                "brier_delta": round(delta_brier, 5),
            }
        return {
            "promote": False,
            "reason": (
                f"Challenger Brier improvement {delta_brier:.4f} below {min_brier_improvement:.4f} threshold "
                f"or ECE degraded ({ece_ch:.4f} vs {ece_champ:.4f})."
            ),
            "brier_delta": round(delta_brier, 5),
        }

    def promote_if_eligible(
        self,
        *,
        challenger_model_id: str,
        challenger_metrics: dict[str, Any],
        family: Optional[str] = None,
    ) -> dict[str, Any]:
        champ = self.registry.get_champion(family=family)
        champ_metrics = champ.get("metrics") if champ else None
        verdict = self.evaluate_challenger(champion_metrics=champ_metrics, challenger_metrics=challenger_metrics)
        if verdict["promote"]:
            promoted = self.registry.promote_to_champion(challenger_model_id, global_champion=(family is None))
            return {**verdict, "champion_model_id": challenger_model_id, "promoted_record": promoted}
        return {**verdict, "champion_model_id": champ["model_id"] if champ else None}

    def rollback(self, target_model_id: str) -> dict[str, Any]:
        restored = self.registry.rollback_to_model(target_model_id)
        return {
            "rolled_back": restored is not None,
            "champion_model_id": restored["model_id"] if restored else None,
        }
