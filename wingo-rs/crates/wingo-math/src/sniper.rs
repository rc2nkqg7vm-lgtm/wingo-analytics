use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditRound {
    pub size_hit: Option<bool>,
    pub unit_pnl: Option<f64>,
}

impl AuditRound {
    fn is_loss(&self) -> bool {
        match (self.size_hit, self.unit_pnl) {
            (Some(false), _) => true,
            (Some(true), _) => false,
            (None, Some(pnl)) => pnl < 0.0,
            (None, None) => false,
        }
    }

    fn is_win(&self) -> bool {
        match (self.size_hit, self.unit_pnl) {
            (Some(true), _) => true,
            (Some(false), _) => false,
            (None, Some(pnl)) => pnl > 0.0,
            (None, None) => false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SniperGateResult {
    pub is_sniper_active: bool,
    pub conviction_tier: String,
    pub recommended_action: String,
    pub predicted_side: Option<String>,
    pub edge_advantage: f64,
    pub reasons: Vec<String>,
}

pub struct SniperParetoGate {
    pub min_consensus: f64,
    pub max_entropy: f64,
    pub min_confidence: f64,
}

impl Default for SniperParetoGate {
    fn default() -> Self {
        Self::new(0.80, 0.40, 0.65)
    }
}

impl SniperParetoGate {
    pub fn new(min_consensus: f64, max_entropy: f64, min_confidence: f64) -> Self {
        Self {
            min_consensus,
            max_entropy,
            min_confidence,
        }
    }

    pub fn evaluate_circuit_breaker(&self, recent_audits: &[AuditRound]) -> (bool, String) {
        let executed: Vec<&AuditRound> = recent_audits
            .iter()
            .filter(|a| a.size_hit.is_some() || a.unit_pnl.is_some_and(|p| p != 0.0))
            .collect();
        if executed.is_empty() {
            return (false, "No executed bet history (standby preserved)".into());
        }

        let mut head_losses = 0usize;
        for a in &executed {
            if a.is_loss() {
                head_losses += 1;
            } else if a.is_win() {
                break;
            }
        }

        let mut tail_losses = 0usize;
        if head_losses < 4 {
            for a in executed.iter().rev() {
                if a.is_loss() {
                    tail_losses += 1;
                } else if a.is_win() {
                    break;
                }
            }
        }

        let consecutive_losses = head_losses.max(tail_losses);
        if consecutive_losses >= 4 {
            return (
                true,
                format!("Consecutive loss streak of {consecutive_losses} rounds detected (threshold >= 4)."),
            );
        }

        let win_len = executed.len().min(15);
        let window = &executed[..win_len];
        if window.len() >= 6 {
            let wins = window.iter().filter(|a| a.is_win()).count();
            let win_rate = wins as f64 / window.len() as f64;
            if win_rate < 0.45 {
                return (
                    true,
                    format!(
                        "Rolling win-rate ({:.1}%) below 45.0% threshold over last {} settled rounds.",
                        win_rate * 100.0,
                        window.len()
                    ),
                );
            }
        }

        (false, "Performance within normal bounds".into())
    }

    pub fn evaluate(
        &self,
        consensus_ratio: f64,
        conformal_set_size: usize,
        entropy_score: f64,
        predicted_side: &str,
        model_confidence: f64,
        recent_audits: Option<&[AuditRound]>,
    ) -> SniperGateResult {
        if let Some(audits) = recent_audits
            && !audits.is_empty()
        {
            let (tripped, cb_reason) = self.evaluate_circuit_breaker(audits);
            if tripped {
                return SniperGateResult {
                    is_sniper_active: false,
                    conviction_tier: "STANDBY".into(),
                    recommended_action: "CAPITAL_PRESERVED".into(),
                    predicted_side: Some(predicted_side.to_string()),
                    edge_advantage: 0.0,
                    reasons: vec![format!(
                        "CAPITAL PRESERVED: {cb_reason} Betting withheld to protect bankroll."
                    )],
                };
            }
        }

        let mut reasons = Vec::new();
        let passes_consensus = consensus_ratio >= self.min_consensus;
        let passes_conformal = conformal_set_size == 1;
        let passes_entropy = entropy_score <= self.max_entropy;
        let passes_conf = model_confidence >= self.min_confidence;

        if !passes_consensus {
            reasons.push(format!(
                "Consensus {:.1}% below required {:.1}%",
                consensus_ratio * 100.0,
                self.min_consensus * 100.0
            ));
        }
        if !passes_conformal {
            reasons.push(format!(
                "Conformal set size {conformal_set_size} is ambiguous (requires singleton)"
            ));
        }
        if !passes_entropy {
            reasons.push(format!(
                "Entropy {entropy_score:.2} above noise ceiling {:.2}",
                self.max_entropy
            ));
        }
        if !passes_conf {
            reasons.push(format!(
                "Confidence {:.1}% below {:.1}%",
                model_confidence * 100.0,
                self.min_confidence * 100.0
            ));
        }

        if passes_consensus && passes_conformal && passes_entropy && passes_conf {
            let tier = if consensus_ratio >= 0.90 { "ULTRA" } else { "HIGH" };
            let edge = (model_confidence - 0.50).max(0.0);
            SniperGateResult {
                is_sniper_active: true,
                conviction_tier: tier.into(),
                recommended_action: format!("BET_{}", predicted_side.to_uppercase()),
                predicted_side: Some(predicted_side.to_string()),
                edge_advantage: edge,
                reasons: vec![format!(
                    "Passed all Pareto gates ({tier} conviction). Edge: +{:.1}%.",
                    edge * 100.0
                )],
            }
        } else {
            SniperGateResult {
                is_sniper_active: false,
                conviction_tier: "PASS".into(),
                recommended_action: "ABSTAIN".into(),
                predicted_side: None,
                edge_advantage: 0.0,
                reasons,
            }
        }
    }
}
