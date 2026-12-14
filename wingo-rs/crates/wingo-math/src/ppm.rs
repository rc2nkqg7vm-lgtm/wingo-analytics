use std::collections::{BTreeSet, HashMap};

#[derive(Debug, Clone)]
pub struct PPMSuffixTree {
    pub max_order: usize,
    pub smoothing: f64,
    contexts: HashMap<Vec<u8>, HashMap<u8, usize>>,
    vocab: BTreeSet<u8>,
}

impl PPMSuffixTree {
    pub fn new(max_order: usize, smoothing: f64) -> Self {
        Self {
            max_order,
            smoothing,
            contexts: HashMap::new(),
            vocab: BTreeSet::new(),
        }
    }

    pub fn fit(&mut self, sequence: &[u8]) {
        self.vocab.clear();
        self.contexts.clear();
        for &sym in sequence {
            self.vocab.insert(sym);
        }
        for i in 0..sequence.len() {
            let target = sequence[i];
            let max_k = i.min(self.max_order);
            for order in 1..=max_k {
                let ctx = sequence[i - order..i].to_vec();
                *self
                    .contexts
                    .entry(ctx)
                    .or_default()
                    .entry(target)
                    .or_insert(0) += 1;
            }
        }
    }

    pub fn predict_proba(&self, history: &[u8]) -> HashMap<u8, f64> {
        if self.vocab.is_empty() {
            return HashMap::new();
        }
        let max_k = history.len().min(self.max_order);
        let v_size = self.vocab.len() as f64;
        for order in (1..=max_k).rev() {
            let ctx = &history[history.len() - order..];
            if let Some(counter) = self.contexts.get(ctx) {
                let total_counts: usize = counter.values().sum();
                let denom = total_counts as f64 + self.smoothing * v_size;
                let mut probs = HashMap::with_capacity(self.vocab.len());
                for &sym in &self.vocab {
                    let c = *counter.get(&sym).unwrap_or(&0) as f64;
                    probs.insert(sym, (c + self.smoothing) / denom);
                }
                return probs;
            }
        }
        let uniform = 1.0 / v_size;
        self.vocab.iter().map(|&s| (s, uniform)).collect()
    }
}
