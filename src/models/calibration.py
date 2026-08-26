"""
Probability Calibration & Brier Scoring for Prediction Markets (Superforecasting)
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple


def brier_score_decomposition(
    predicted_probs: np.ndarray,
    outcomes: np.ndarray,
    n_bins: int = 10
) -> Dict[str, float]:
    """
    Computes Brier Score and Murphy's 3-component decomposition:
    BS = Reliability - Resolution + Uncertainty
    """
    p = np.clip(predicted_probs, 0.0, 1.0)
    y = np.clip(outcomes, 0.0, 1.0)
    n = len(p)
    assert n > 0, "Need at least 1 observation"
    
    total_bs = float(np.mean((p - y) ** 2))
    base_rate = float(np.mean(y))
    uncertainty = base_rate * (1.0 - base_rate)
    
    # Bin predictions for reliability / resolution
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.digitize(p, bin_edges) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)
    
    reliability = 0.0
    resolution = 0.0
    
    for k in range(n_bins):
        mask = (bin_indices == k)
        n_k = np.sum(mask)
        if n_k > 0:
            p_k_bar = np.mean(p[mask])
            y_k_bar = np.mean(y[mask])
            reliability += (n_k / n) * ((p_k_bar - y_k_bar) ** 2)
            resolution += (n_k / n) * ((y_k_bar - base_rate) ** 2)
            
    return {
        "brier_score": total_bs,
        "reliability": float(reliability),
        "resolution": float(resolution),
        "uncertainty": float(uncertainty)
    }


def platt_scale_probabilities(
    raw_predictions: np.ndarray,
    true_labels: np.ndarray
) -> Tuple[float, float]:
    """
    Fits Platt scaling logistic sigmoid parameters A and B:
    P(y = 1 | z) = 1 / (1 + exp(A * z + B))
    """
    from scipy.optimize import minimize
    
    z = raw_predictions
    y = true_labels
    
    def log_loss_obj(params):
        A, B = params
        prob = 1.0 / (1.0 + np.exp(np.clip(A * z + B, -30.0, 30.0)))
        eps = 1e-15
        prob = np.clip(prob, eps, 1.0 - eps)
        loss = -np.mean(y * np.log(prob) + (1.0 - y) * np.log(1.0 - prob))
        return loss

    res = minimize(log_loss_obj, [1.0, 0.0], method='L-BFGS-B')
    A, B = res.x
    return float(A), float(B)