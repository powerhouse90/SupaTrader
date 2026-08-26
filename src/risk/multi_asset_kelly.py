"""
Multi-Asset Kelly Capital Growth Optimization (Kelly Criterion, MacLean/Thorp/Ziemba)
"""

import numpy as np
import pandas as pd
from typing import Optional


def multi_asset_kelly_weights(
    expected_excess_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    fractional_multiplier: float = 0.5,
    max_total_leverage: float = 2.0,
    max_single_weight: float = 1.0
) -> pd.Series:
    """
    Computes unconstrained or leverage-capped Multi-Asset Kelly weights:
    f* = gamma * Sigma^{-1} (mu - r)
    """
    mu = expected_excess_returns.values
    cov = cov_matrix.values
    
    # Regularized matrix inverse
    n = len(mu)
    reg_cov = cov + 1e-6 * np.eye(n)
    inv_cov = np.linalg.pinv(reg_cov)
    
    raw_f = np.dot(inv_cov, mu)
    
    # Apply fractional safety factor (e.g. Half-Kelly = 0.5)
    f_safe = raw_f * fractional_multiplier
    
    # Enforce single position cap
    f_safe = np.clip(f_safe, -max_single_weight, max_single_weight)
    
    # Enforce total portfolio gross leverage cap
    total_leverage = np.sum(np.abs(f_safe))
    if total_leverage > max_total_leverage:
        f_safe = f_safe * (max_total_leverage / total_leverage)
        
    return pd.Series(f_safe, index=expected_excess_returns.index)