use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TdaFeatures {
    pub tda_betti_0_count: f64,
    pub tda_betti_1_count: f64,
    pub tda_max_lifespan: f64,
    pub tda_mean_lifespan: f64,
    pub tda_persistent_entropy: f64,
    pub tda_wasserstein_amplitude: f64,
}

pub fn takens_delay_embedding(series: &[f64], dim: usize, delay: usize) -> Vec<Vec<f64>> {
    let d = dim.max(1);
    let tau = delay.max(1);
    let finite: Vec<f64> = series.iter().copied().filter(|v| v.is_finite()).collect();
    let n = finite.len();
    let span = (d - 1) * tau;
    if n <= span {
        if n == 0 {
            return vec![vec![0.0; d]];
        }
        let last = finite[n - 1];
        let row: Vec<f64> = (0..d)
            .map(|i| finite.get(i).copied().unwrap_or(last))
            .collect();
        return vec![row];
    }

    let num_points = n - span;
    let mut embedded = Vec::with_capacity(num_points);
    for r in 0..num_points {
        let mut pt = Vec::with_capacity(d);
        for c in 0..d {
            pt.push(finite[r + c * tau]);
        }
        embedded.push(pt);
    }
    embedded
}

struct UnionFind {
    parent: Vec<usize>,
    rank: Vec<u32>,
    birth: Vec<f64>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
            birth: vec![0.0; n],
        }
    }

    fn find(&mut self, mut i: usize) -> usize {
        while self.parent[i] != i {
            self.parent[i] = self.parent[self.parent[i]];
            i = self.parent[i];
        }
        i
    }

    fn union(&mut self, i: usize, j: usize, distance: f64) -> Option<(f64, f64)> {
        let root_i = self.find(i);
        let root_j = self.find(j);
        if root_i == root_j {
            return None;
        }

        let min_birth = self.birth[root_i].min(self.birth[root_j]);
        let (mut older, mut younger) = if self.birth[root_i] <= self.birth[root_j] {
            (root_i, root_j)
        } else {
            (root_j, root_i)
        };
        let death_pair = (self.birth[younger], distance);

        if self.rank[older] < self.rank[younger] {
            std::mem::swap(&mut older, &mut younger);
        }
        self.parent[younger] = older;
        self.birth[older] = min_birth;
        if self.rank[older] == self.rank[younger] {
            self.rank[older] += 1;
        }
        Some(death_pair)
    }
}

pub type PersistenceDiagrams = (Vec<(f64, f64)>, Vec<(f64, f64)>);

pub fn vietoris_rips_filtration(
    points: &[Vec<f64>],
    max_radius: Option<f64>,
) -> PersistenceDiagrams {
    let n_points = points.len();
    if n_points < 2 {
        return (vec![(0.0, f64::INFINITY)], Vec::new());
    }

    let mut edges: Vec<(f64, usize, usize)> = Vec::with_capacity(n_points * (n_points - 1) / 2);
    let mut max_seen = 0.0f64;
    for i in 0..n_points {
        for j in (i + 1)..n_points {
            let mut sum_sq = 0.0f64;
            for (a, b) in points[i].iter().zip(points[j].iter()) {
                let diff = a - b;
                sum_sq += diff * diff;
            }
            let d = sum_sq.sqrt();
            if d > max_seen {
                max_seen = d;
            }
            edges.push((d, i, j));
        }
    }
    let cutoff = max_radius.unwrap_or(max_seen);
    edges.retain(|&(d, _, _)| d <= cutoff);
    edges.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let mut uf = UnionFind::new(n_points);
    let mut dgm0 = Vec::new();
    let mut dgm1 = Vec::new();

    for (d, u, v) in edges {
        let ru = uf.find(u);
        let rv = uf.find(v);
        if ru != rv {
            if let Some(pair) = uf.union(u, v, d)
                && pair.1 > pair.0
            {
                dgm0.push(pair);
            }
        } else if d > 0.0 {
            dgm1.push((d, d * 1.414));
        }
    }
    dgm0.push((0.0, f64::INFINITY));
    (dgm0, dgm1)
}

pub fn extract_topological_features(series: &[f64], dim: usize, delay: usize) -> TdaFeatures {
    let d = dim.max(1);
    let tau = delay.max(1);
    let finite: Vec<f64> = series.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.len() < (d * tau + 2) {
        return TdaFeatures {
            tda_betti_0_count: 1.0,
            tda_betti_1_count: 0.0,
            tda_max_lifespan: 0.0,
            tda_mean_lifespan: 0.0,
            tda_persistent_entropy: 0.0,
            tda_wasserstein_amplitude: 0.0,
        };
    }

    let mut embedded = takens_delay_embedding(&finite, d, tau);
    if embedded.len() > 60 {
        let start = embedded.len() - 60;
        embedded = embedded.split_off(start);
    }

    let (dgm0, dgm1) = vietoris_rips_filtration(&embedded, None);
    let mut lifespans: Vec<f64> = dgm0
        .iter()
        .filter(|(_, death)| death.is_finite())
        .map(|(b, death)| death - b)
        .collect();
    lifespans.extend(dgm1.iter().map(|(b, death)| death - b));

    if lifespans.is_empty() {
        return TdaFeatures {
            tda_betti_0_count: 1.0,
            tda_betti_1_count: 0.0,
            tda_max_lifespan: 0.0,
            tda_mean_lifespan: 0.0,
            tda_persistent_entropy: 0.0,
            tda_wasserstein_amplitude: 0.0,
        };
    }

    let max_life = lifespans.iter().copied().fold(0.0f64, f64::max);
    let total_life: f64 = lifespans.iter().sum();
    let mean_life = total_life / (lifespans.len() as f64);

    let norm_entropy = if total_life > 1e-9 {
        let probs: Vec<f64> = lifespans
            .iter()
            .copied()
            .filter(|&l| l > 0.0)
            .map(|l| l / total_life)
            .collect();
        let ent: f64 = probs.iter().map(|&p| -p * p.log2()).sum();
        let max_ent = if probs.len() > 1 {
            (probs.len() as f64).log2()
        } else {
            1.0
        };
        if max_ent > 0.0 {
            (ent / max_ent).clamp(0.0, 1.0)
        } else {
            0.0
        }
    } else {
        0.0
    };

    let wasserstein = lifespans.iter().map(|&l| l * l).sum::<f64>().sqrt();

    TdaFeatures {
        tda_betti_0_count: dgm0.len() as f64,
        tda_betti_1_count: dgm1.len() as f64,
        tda_max_lifespan: max_life,
        tda_mean_lifespan: mean_life,
        tda_persistent_entropy: norm_entropy,
        tda_wasserstein_amplitude: wasserstein,
    }
}
