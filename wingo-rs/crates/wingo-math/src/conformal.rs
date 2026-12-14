use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConformalPredictionResult {
    pub prediction_set: BTreeSet<usize>,
    pub set_size: usize,
    pub probabilities: BTreeMap<usize, f64>,
    pub confidence_level: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConformalDecision {
    pub action: String,
    pub target_label: Option<usize>,
    pub confidence: f64,
    pub reason: String,
}

pub struct SplitConformalClassifier {
    pub alpha: f64,
    pub confidence_level: f64,
    pub threshold: f64,
    pub is_calibrated: bool,
    pub cal_scores: Vec<f64>,
}

impl SplitConformalClassifier {
    pub fn new(alpha: f64) -> Self {
        Self {
            alpha,
            confidence_level: 1.0 - alpha,
            threshold: 0.5,
            is_calibrated: false,
            cal_scores: Vec::new(),
        }
    }

    pub fn calibrate(&mut self, probabilities: &[Vec<f64>], y_true: &[usize]) -> Result<(), String> {
        let n = y_true.len();
        if n == 0 || probabilities.len() != n {
            return Err("Mismatched or empty calibration arrays.".into());
        }
        let n_cols = probabilities[0].len();
        if n_cols == 0 || probabilities.iter().any(|row| row.len() != n_cols) {
            return Err("Inconsistent probability row width.".into());
        }
        let mut scores = Vec::with_capacity(n);
        for (i, &label) in y_true.iter().enumerate() {
            if label >= n_cols {
                return Err("Calibration labels out of bounds for probability columns.".into());
            }
            let p_raw = probabilities[i][label];
            let p = if p_raw.is_finite() { p_raw } else { 0.0 };
            scores.push(1.0 - p);
        }
        scores.sort_by(|a, b| a.total_cmp(b));
        self.cal_scores = scores;

        let q_level = (((n + 1) as f64 * (1.0 - self.alpha)).ceil() / n as f64).clamp(0.0, 1.0);
        let idx = ((q_level * (n - 1) as f64).ceil() as usize).min(n - 1);
        let q_val = self.cal_scores[idx];
        self.threshold = (1.0 - q_val).clamp(0.0, 1.0);
        self.is_calibrated = true;
        Ok(())
    }

    pub fn predict_set(&self, prob_vector: &[f64]) -> ConformalPredictionResult {
        let mut accepted = BTreeSet::new();
        let mut probs = BTreeMap::new();
        for (k, &p) in prob_vector.iter().enumerate() {
            probs.insert(k, p);
            if p >= self.threshold {
                accepted.insert(k);
            }
        }
        ConformalPredictionResult {
            set_size: accepted.len(),
            prediction_set: accepted,
            probabilities: probs,
            confidence_level: self.confidence_level,
        }
    }
}

pub struct ConformalAbstentionPolicy {
    pub min_confidence: f64,
}

impl ConformalAbstentionPolicy {
    pub fn new(min_confidence: f64) -> Self {
        Self { min_confidence }
    }

    pub fn evaluate(&self, result: &ConformalPredictionResult) -> ConformalDecision {
        if result.set_size == 1 {
            let label = *result.prediction_set.iter().next().unwrap_or(&0);
            let prob = *result.probabilities.get(&label).unwrap_or(&0.0);
            if prob >= self.min_confidence {
                ConformalDecision {
                    action: "BET".into(),
                    target_label: Some(label),
                    confidence: prob,
                    reason: format!(
                        "Conformal singleton {{{label}}} with {:.0}% coverage guarantee.",
                        result.confidence_level * 100.0
                    ),
                }
            } else {
                ConformalDecision {
                    action: "ABSTAIN".into(),
                    target_label: None,
                    confidence: prob,
                    reason: format!(
                        "Singleton confidence {:.1}% below minimum threshold {:.1}%.",
                        prob * 100.0,
                        self.min_confidence * 100.0
                    ),
                }
            }
        } else if result.set_size > 1 {
            let max_p = result.probabilities.values().copied().fold(0.0_f64, f64::max);
            ConformalDecision {
                action: "ABSTAIN".into(),
                target_label: None,
                confidence: max_p,
                reason: format!(
                    "Ambiguous conformal set size {}. Protecting bankroll.",
                    result.set_size
                ),
            }
        } else {
            ConformalDecision {
                action: "ABSTAIN".into(),
                target_label: None,
                confidence: 0.0,
                reason: "Out-of-distribution anomaly detected (empty prediction set).".into(),
            }
        }
    }
}
