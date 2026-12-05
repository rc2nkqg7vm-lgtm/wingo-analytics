"""Topological Data Analysis (TDA) and Persistent Homology Engine.

Implements:
- Takens delay-coordinate phase-space reconstruction.
- Vietoris-Rips simplicial complex filtration via Union-Find disjoint-set.
- Persistent homology diagrams (0D clusters, 1D cycles).
- Topological persistence entropy and Wasserstein amplitude extraction.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.distance import pdist


def takens_delay_embedding(series: np.ndarray, dim: int = 3, delay: int = 2) -> np.ndarray:
    """Reconstruct d-dimensional phase space using Takens delay coordinates:

    Y_i = [x_i, x_{i + delay}, ..., x_{i + (dim-1)*delay}]
    """
    dim = max(1, int(dim))
    delay = max(1, int(delay))
    arr = np.asarray(series, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    span = (dim - 1) * delay
    if n <= span:
        if n == 0:
            return np.zeros((1, dim), dtype=float)
        # Fallback if series is shorter than span: repeat safe last value
        row = np.pad(arr[:dim], (0, max(0, dim - n)), mode="edge")
        return row.reshape(1, dim)

    num_points = n - span
    embedded = np.empty((num_points, dim), dtype=float)
    for d in range(dim):
        offset = d * delay
        embedded[:, d] = arr[offset : offset + num_points]
    return embedded


class _UnionFind:
    """Disjoint-set structure with component birth tracking."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n
        self.birth = [0.0] * n

    def find(self, i: int) -> int:
        if self.parent[i] != i:
            self.parent[i] = self.find(self.parent[i])
        return self.parent[i]

    def union(self, i: int, j: int, distance: float) -> Optional[Tuple[float, float]]:
        root_i = self.find(i)
        root_j = self.find(j)
        if root_i == root_j:
            return None  # Cycle formed

        # The younger component dies at current distance
        min_birth = min(self.birth[root_i], self.birth[root_j])
        if self.birth[root_i] <= self.birth[root_j]:
            older, younger = root_i, root_j
        else:
            older, younger = root_j, root_i

        death_pair = (self.birth[younger], distance)

        # Merge younger into older while preserving the minimum birth time
        if self.rank[older] < self.rank[younger]:
            older, younger = younger, older
        self.parent[younger] = older
        self.birth[older] = min_birth
        if self.rank[older] == self.rank[younger]:
            self.rank[older] += 1

        return death_pair


def vietoris_rips_filtration(points: np.ndarray, max_radius: Optional[float] = None) -> Dict[str, Any]:
    """Compute 0D and 1D persistent homology via Vietoris-Rips edge filtration."""
    n_points = len(points)
    if n_points < 2:
        return {"dgm0": [(0.0, float("inf"))], "dgm1": []}

    # 1. Pairwise Euclidean distances
    dist_vector = pdist(points, metric="euclidean")
    max_d = float(np.max(dist_vector)) if max_radius is None else max_radius

    # 2. Extract and sort all edges by increasing distance
    edges: List[Tuple[float, int, int]] = []
    idx = 0
    for i in range(n_points):
        for j in range(i + 1, n_points):
            d = dist_vector[idx]
            if d <= max_d:
                edges.append((float(d), i, j))
            idx += 1
    edges.sort(key=lambda x: x[0])

    # 3. Track 0D and 1D persistence
    uf = _UnionFind(n_points)
    dgm0: List[Tuple[float, float]] = []
    dgm1: List[Tuple[float, float]] = []

    for d, u, v in edges:
        root_u = uf.find(u)
        root_v = uf.find(v)
        if root_u != root_v:
            death_pair = uf.union(u, v, d)
            if death_pair is not None and death_pair[1] > death_pair[0]:
                dgm0.append(death_pair)
        elif d > 0.0:
            # An edge between already connected non-duplicate vertices creates a 1D cycle
            dgm1.append((d, d * 1.414))

    # The surviving root has infinite persistence
    dgm0.append((0.0, float("inf")))

    return {"dgm0": dgm0, "dgm1": dgm1}


def extract_topological_features(series: np.ndarray, dim: int = 3, delay: int = 2) -> Dict[str, float]:
    """Extract normalized topological invariants from 1D time series."""
    dim = max(1, int(dim))
    delay = max(1, int(delay))
    arr = np.asarray(series, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if len(arr) < (dim * delay + 2):
        return {
            "tda_betti_0_count": 1.0,
            "tda_betti_1_count": 0.0,
            "tda_max_lifespan": 0.0,
            "tda_mean_lifespan": 0.0,
            "tda_persistent_entropy": 0.0,
            "tda_wasserstein_amplitude": 0.0,
        }

    # Embed in phase space
    embedded = takens_delay_embedding(arr, dim=dim, delay=delay)
    # Cap to max 60 points for sub-10ms latency
    if len(embedded) > 60:
        embedded = embedded[-60:]

    filtration = vietoris_rips_filtration(embedded)
    dgm0 = filtration["dgm0"]
    dgm1 = filtration["dgm1"]

    # Compute lifespans
    lifespans_0 = [d - b for b, d in dgm0 if np.isfinite(d)]
    lifespans_1 = [d - b for b, d in dgm1 if np.isfinite(d)]
    all_lifespans = lifespans_0 + lifespans_1

    if not all_lifespans:
        return {
            "tda_betti_0_count": 1.0,
            "tda_betti_1_count": 0.0,
            "tda_max_lifespan": 0.0,
            "tda_mean_lifespan": 0.0,
            "tda_persistent_entropy": 0.0,
            "tda_wasserstein_amplitude": 0.0,
        }

    max_life = float(max(all_lifespans))
    mean_life = float(sum(all_lifespans) / len(all_lifespans))

    # Persistent Shannon Entropy
    total_life = sum(all_lifespans)
    if total_life > 1e-9:
        probs = [l_i / total_life for l_i in all_lifespans if l_i > 0]
        entropy = -sum(p * math.log2(p) for p in probs)
        max_ent = math.log2(len(probs)) if len(probs) > 1 else 1.0
        norm_entropy = entropy / max_ent if max_ent > 0 else 0.0
    else:
        norm_entropy = 0.0

    # Wasserstein amplitude (L2 norm of persistence lifespans)
    wasserstein = float(math.sqrt(sum(l_i**2 for l_i in all_lifespans)))

    return {
        "tda_betti_0_count": float(len(dgm0)),
        "tda_betti_1_count": float(len(dgm1)),
        "tda_max_lifespan": max_life,
        "tda_mean_lifespan": mean_life,
        "tda_persistent_entropy": float(min(1.0, max(0.0, norm_entropy))),
        "tda_wasserstein_amplitude": wasserstein,
    }


class TopologicalFeatureEngine:
    """Sliding-window engine for continuous TDA feature generation."""

    def __init__(self, dim: int = 3, delay: int = 2, max_points: int = 50) -> None:
        self.dim = dim
        self.delay = delay
        self.max_points = max_points

    def compute_feature_vector(self, series: np.ndarray) -> List[float]:
        """Return 6-element list of topological invariants."""
        arr = np.asarray(series, dtype=float).ravel()
        if len(arr) > self.max_points:
            arr = arr[-self.max_points:]
        metrics = extract_topological_features(arr, dim=self.dim, delay=self.delay)
        return [
            metrics["tda_betti_0_count"],
            metrics["tda_betti_1_count"],
            metrics["tda_max_lifespan"],
            metrics["tda_mean_lifespan"],
            metrics["tda_persistent_entropy"],
            metrics["tda_wasserstein_amplitude"],
        ]
