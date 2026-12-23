"""
Data & Concept Drift Detector for Network Traffic Features.
Calculates Population Stability Index (PSI) to detect statistical distribution shifts.

Author: Nancy (Machine Learning & ML Backend Lead)
"""
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


class DriftDetector:
    """Monitors live network traffic features for statistical distribution drift."""

    def __init__(self, reference_features: np.ndarray, num_bins: int = 10):
        """Initializes detector by precomputing quantile bin thresholds on reference data."""
        if reference_features.ndim == 1:
            reference_features = reference_features.reshape(-1, 1)
        self.num_bins = max(num_bins, 2)
        self.reference_features = reference_features
        self.num_features = reference_features.shape[1]
        self.bin_edges = self._calculate_bin_edges(reference_features)
        self.ref_distributions = self._calculate_bin_distributions(reference_features, self.bin_edges)

    def _calculate_bin_edges(self, data: np.ndarray) -> List[np.ndarray]:
        """Calculates quantile bin edges for each feature column on reference data."""
        edges = []
        for col_idx in range(data.shape[1]):
            col = data[:, col_idx]
            percentiles = np.linspace(0, 100, self.num_bins + 1)
            quantiles = np.percentile(col, percentiles)
            # Add small epsilon to boundaries to prevent border collision
            quantiles[0] -= 1e-5
            quantiles[-1] += 1e-5
            edges.append(np.unique(quantiles))
        return edges

    def _calculate_bin_distributions(self, data: np.ndarray, edges: List[np.ndarray]) -> List[np.ndarray]:
        """Calculates relative frequencies across bins for each feature column."""
        distributions = []
        for col_idx in range(data.shape[1]):
            col = data[:, col_idx]
            counts, _ = np.histogram(col, bins=edges[col_idx])
            # Laplace smoothing to prevent division by zero in log terms
            probs = (counts + 1e-4) / (len(col) + 1e-4 * len(counts))
            distributions.append(probs)
        return distributions

    def calculate_psi(self, current_features: np.ndarray) -> np.ndarray:
        """Computes Population Stability Index (PSI) for each feature column."""
        if current_features.ndim == 1:
            current_features = current_features.reshape(-1, 1)
        curr_distributions = self._calculate_bin_distributions(current_features, self.bin_edges)
        psi_values = []
        for col_idx in range(len(self.ref_distributions)):
            ref_p = self.ref_distributions[col_idx]
            curr_p = curr_distributions[col_idx]
            # Standard PSI formula: sum((A - E) * ln(A / E))
            psi = np.sum((curr_p - ref_p) * np.log(curr_p / ref_p))
            psi_values.append(max(float(psi), 0.0))
        return np.array(psi_values, dtype=np.float32)

    def evaluate_drift(self, current_features: np.ndarray, threshold: float = 0.25) -> Dict[str, Any]:
        """Flags features with significant distribution drift (PSI >= threshold)."""
        psi_scores = self.calculate_psi(current_features)
        drifted_indices = np.where(psi_scores >= threshold)[0].tolist()
        return {
            "mean_psi": round(float(np.mean(psi_scores)), 4),
            "max_psi": round(float(np.max(psi_scores)), 4),
            "drift_detected": bool(len(drifted_indices) > 0),
            "drifted_feature_count": len(drifted_indices),
            "drifted_feature_indices": drifted_indices,
            "threshold_used": float(threshold),
            "status": "DRIFT_ALERT" if len(drifted_indices) > 0 else "STABLE",
        }
